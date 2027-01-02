//! Durable run checkpointing for PraisonAI agents.
//!
//! Attach a [`CheckpointStore`] to an agent with
//! [`AgentBuilder::checkpoint_store`](crate::AgentBuilder::checkpoint_store) to
//! persist step-boundary snapshots during runs and recover from crashes or
//! mid-run failures via [`Agent::resume_run`](crate::Agent::resume_run).

use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::agent::ToolCallRecord;
use crate::error::{Error, Result};
use crate::llm::{Message, ToolCall, Usage};
use crate::session::write_private_atomic;
use crate::sync;

/// Validate that a caller-supplied `run_id` is not empty or blank.
pub(crate) fn validate_run_id(run_id: &str) -> Result<()> {
    if run_id.trim().is_empty() {
        return Err(Error::config("run_id must not be empty"));
    }
    Ok(())
}

/// Default directory for [`FileCheckpointStore`].
fn default_checkpoint_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".praisonai")
        .join("checkpoints")
}

/// Lifecycle state of a persisted [`RunCheckpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointStatus {
    /// The run is actively executing or paused mid-flight.
    InProgress,
    /// The run finished successfully; `final_text` holds the accepted answer.
    Completed,
    /// The run stopped with an error and can be inspected or resumed.
    Failed,
}

/// Durable snapshot of an agent run at a step boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RunCheckpoint {
    /// Unique identifier for this run.
    pub run_id: String,
    /// Name of the agent that produced this checkpoint.
    pub agent_name: String,
    /// Zero-based step index of the run.
    pub step: usize,
    /// Index in `messages` where the active turn begins (used on resume to avoid
    /// duplicating prior conversation history when committing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_start: Option<usize>,
    /// Active run messages / turn state to resume from.
    pub messages: Vec<Message>,
    /// Tool calls emitted for `step` that have not yet finished.
    #[serde(default)]
    pub pending_tool_calls: Vec<ToolCall>,
    /// Tool calls already settled across completed steps of this run.
    #[serde(default)]
    pub completed_tool_calls: Vec<ToolCallRecord>,
    /// Accumulated token usage across completed model calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Accepted final answer text when `status` is [`CheckpointStatus::Completed`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_text: Option<String>,
    /// Lifecycle status of this checkpoint.
    pub status: CheckpointStatus,
    /// Last update timestamp in RFC 3339 / ISO 8601 format.
    pub updated_at: String,
}

impl RunCheckpoint {
    /// Create a new in-progress checkpoint for `run_id` and `agent_name`.
    pub fn new(run_id: impl Into<String>, agent_name: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            agent_name: agent_name.into(),
            step: 0,
            turn_start: None,
            messages: Vec::new(),
            pending_tool_calls: Vec::new(),
            completed_tool_calls: Vec::new(),
            usage: None,
            final_text: None,
            status: CheckpointStatus::InProgress,
            updated_at: chrono::Utc::now().to_rfc3339(),
        }
    }
}

/// Persistence backend for durable agent run checkpoints.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Persist or overwrite a checkpoint keyed by `checkpoint.run_id`.
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()>;

    /// Load the stored checkpoint for `run_id`, or `None` if absent.
    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>>;

    /// Delete any stored checkpoint for `run_id`. Deleting a non-existent
    /// checkpoint succeeds as a no-op.
    async fn delete(&self, run_id: &str) -> Result<()>;
}

/// A shared checkpoint store is a checkpoint store, so one
/// `Arc<dyn CheckpointStore>` can be passed anywhere a `CheckpointStore` is
/// accepted.
#[async_trait]
impl<T: CheckpointStore + ?Sized> CheckpointStore for Arc<T> {
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()> {
        (**self).save(checkpoint).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>> {
        (**self).load(run_id).await
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        (**self).delete(run_id).await
    }
}

/// In-memory checkpoint store backed by a poison-safe `RwLock`.
#[derive(Debug, Default)]
pub struct InMemoryCheckpointStore {
    checkpoints: RwLock<HashMap<String, RunCheckpoint>>,
}

impl InMemoryCheckpointStore {
    /// Create an empty in-memory checkpoint store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl CheckpointStore for InMemoryCheckpointStore {
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()> {
        validate_run_id(&checkpoint.run_id)?;
        sync::write(&self.checkpoints).insert(checkpoint.run_id.clone(), checkpoint.clone());
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>> {
        validate_run_id(run_id)?;
        Ok(sync::read(&self.checkpoints).get(run_id).cloned())
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        validate_run_id(run_id)?;
        sync::write(&self.checkpoints).remove(run_id);
        Ok(())
    }
}

/// Produce a deterministic, collision-resistant, path-traversal-safe file name
/// strictly confined to a single directory component.
fn checkpoint_file_name(run_id: &str) -> String {
    let digest = format!("{:x}", Sha256::digest(run_id.as_bytes()));
    let sanitized: String = run_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let prefix = sanitized.trim_matches(|c| c == '_' || c == '-');
    if prefix.is_empty() {
        format!("run-{}.json", &digest[..24])
    } else {
        format!("{prefix}-{}.json", &digest[..16])
    }
}

/// Striped process-local lock serializing file operations for the same `run_id`.
/// Acquired only inside synchronous blocking closures, never across `.await`.
fn lock_run_id(run_id: &str) -> MutexGuard<'static, ()> {
    static LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    run_id.hash(&mut hasher);
    let index = (hasher.finish() % LOCKS.len() as u64) as usize;
    LOCKS[index].lock().unwrap_or_else(PoisonError::into_inner)
}

/// File-based durable checkpoint store.
///
/// Stores one JSON file per `run_id` using atomic owner-private writes
/// (`0600` on Unix) and hashed file names so untrusted `run_id` values such as
/// `"../../etc/passwd"` can never escape the configured directory.
#[derive(Debug, Clone)]
pub struct FileCheckpointStore {
    checkpoint_dir: PathBuf,
}

impl FileCheckpointStore {
    /// Create a file checkpoint store in the default directory
    /// (`~/.praisonai/checkpoints`).
    pub fn new() -> Self {
        Self::with_dir(default_checkpoint_dir())
    }

    /// Create a file checkpoint store rooted at `dir`. The directory is created
    /// lazily on the first [`save`](CheckpointStore::save).
    pub fn with_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            checkpoint_dir: dir.into(),
        }
    }

    /// Directory where checkpoint files are stored.
    pub fn dir(&self) -> &Path {
        &self.checkpoint_dir
    }

    fn path_for(&self, run_id: &str) -> PathBuf {
        self.checkpoint_dir.join(checkpoint_file_name(run_id))
    }

    async fn run_blocking<F, T>(f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::spawn_blocking(f)
                .await
                .map_err(|e| Error::memory(format!("checkpoint storage task failed: {e}")))?
        } else {
            f()
        }
    }
}

impl Default for FileCheckpointStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl CheckpointStore for FileCheckpointStore {
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()> {
        validate_run_id(&checkpoint.run_id)?;
        let path = self.path_for(&checkpoint.run_id);
        let run_id = checkpoint.run_id.clone();
        let checkpoint = checkpoint.clone();
        Self::run_blocking(move || {
            let _guard = lock_run_id(&run_id);
            let json = serde_json::to_vec_pretty(&checkpoint)?;
            write_private_atomic(&path, &json).map_err(|e| {
                Error::from(e)
                    .with_context(format!("cannot write checkpoint file {}", path.display()))
            })
        })
        .await
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>> {
        validate_run_id(run_id)?;
        let path = self.path_for(run_id);
        let expected_id = run_id.to_string();
        Self::run_blocking(move || {
            let _guard = lock_run_id(&expected_id);
            let content = match fs::read_to_string(&path) {
                Ok(content) => content,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => {
                    return Err(Error::from(e)
                        .with_context(format!("cannot read checkpoint file {}", path.display())));
                }
            };
            let checkpoint: RunCheckpoint = serde_json::from_str(&content).map_err(|e| {
                Error::from(e)
                    .with_context(format!("checkpoint file {} is damaged", path.display()))
            })?;
            if checkpoint.run_id != expected_id {
                return Err(Error::config(format!(
                    "checkpoint file {} belongs to run '{}', not '{}'",
                    path.display(),
                    checkpoint.run_id,
                    expected_id
                )));
            }
            Ok(Some(checkpoint))
        })
        .await
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        validate_run_id(run_id)?;
        let path = self.path_for(run_id);
        let run_id = run_id.to_string();
        Self::run_blocking(move || {
            let _guard = lock_run_id(&run_id);
            match fs::remove_file(&path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(Error::from(e)
                    .with_context(format!("cannot delete checkpoint file {}", path.display()))),
            }
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsutil::TempDir;

    #[test]
    fn checkpoint_file_name_blocks_traversal_and_special_chars() {
        for tricky in [
            "../../etc/passwd",
            "..\\..\\Windows\\System32\\config",
            "CON",
            "NUL",
            "///...",
            "---___",
            "a/b/c:d*e?f",
        ] {
            let name = checkpoint_file_name(tricky);
            assert!(!name.contains('/'), "{tricky} -> {name}");
            assert!(!name.contains('\\'), "{tricky} -> {name}");
            assert!(!name.contains(".."), "{tricky} -> {name}");
            assert!(name.ends_with(".json"), "{tricky} -> {name}");
            assert!(name.len() < 128, "{tricky} -> {name}");
        }
        assert_ne!(
            checkpoint_file_name("../../etc/passwd"),
            checkpoint_file_name("____etc_passwd")
        );
    }

    #[tokio::test]
    async fn in_memory_and_file_stores_reject_blank_run_ids() {
        let mem = InMemoryCheckpointStore::new();
        assert!(mem.load("   ").await.is_err());
        assert!(mem.delete("").await.is_err());
        assert!(mem.save(&RunCheckpoint::new(" ", "agent")).await.is_err());

        let dir = TempDir::new();
        let file = FileCheckpointStore::with_dir(&dir.0);
        assert!(file.load("").await.is_err());
        assert!(file.delete("  ").await.is_err());
        assert!(file.save(&RunCheckpoint::new("", "agent")).await.is_err());
    }
}
