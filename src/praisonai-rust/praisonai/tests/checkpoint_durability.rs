//! Integration tests for durable run checkpointing, `RunOutput`/`ToolCallRecord`
//! serialization, and deterministic tool idempotency keys.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use praisonai::{
    current_idempotency_key, current_tool_context, tool, Agent, CheckpointStatus, CheckpointStore,
    Error, FileCheckpointStore, InMemoryCheckpointStore, InMemorySessionStore, LlmErrorKind,
    LlmFailure, LlmProvider, LlmResponse, Memory, MemoryAdapter, MemoryConfig, Message,
    MockLlmProvider, Result, Role, RunCheckpoint, RunOutput, SessionStore, Tool, ToolCall,
    ToolCallRecord, ToolDefinition, ToolExecutionContext, Usage,
};
use serde_json::{json, Value};

/// Temporary directory removed automatically on drop.
struct TestDir(std::path::PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "praisonai-checkpoint-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Recording tool that captures `ToolExecutionContext` and counts invocations.
struct RecordingTool {
    name: String,
    calls: Arc<AtomicUsize>,
    seen_contexts: Arc<Mutex<Vec<ToolExecutionContext>>>,
    seen_keys: Arc<Mutex<Vec<String>>>,
}

impl RecordingTool {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            calls: Arc::new(AtomicUsize::new(0)),
            seen_contexts: Arc::new(Mutex::new(Vec::new())),
            seen_keys: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl Tool for RecordingTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "Records calls and active ToolExecutionContext"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "value": { "type": "string" }
            }
        })
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let ctx = current_tool_context()
            .ok_or_else(|| Error::tool("missing task-local ToolExecutionContext"))?;
        let key = current_idempotency_key()
            .ok_or_else(|| Error::tool("missing task-local idempotency_key"))?;
        assert_eq!(ctx.idempotency_key, key);
        self.seen_contexts
            .lock()
            .expect("lock contexts")
            .push(ctx.clone());
        self.seen_keys.lock().expect("lock keys").push(key.clone());
        Ok(json!({
            "ok": true,
            "idempotency_key": key,
            "arg": args.get("value").cloned().unwrap_or(Value::Null),
        }))
    }
}

#[tool(description = "Macro tool that echoes its deterministic idempotency key")]
async fn echo_idempotency_key(label: String) -> String {
    let key = current_idempotency_key().unwrap_or_else(|| "NONE".to_string());
    format!("{label}:{key}")
}

#[tool(description = "Sync macro tool that echoes its deterministic idempotency key")]
fn echo_sync_idempotency_key(label: String) -> String {
    let key = current_idempotency_key().unwrap_or_else(|| "NONE".to_string());
    format!("sync:{label}:{key}")
}

/// Provider that returns a scripted sequence of `Result<LlmResponse>`.
struct ScriptedProvider {
    responses: Mutex<std::collections::VecDeque<Result<LlmResponse>>>,
    calls: AtomicUsize,
    requests: Mutex<Vec<Vec<Message>>>,
}

impl ScriptedProvider {
    fn new(responses: Vec<Result<LlmResponse>>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            calls: AtomicUsize::new(0),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn requests(&self) -> Vec<Vec<Message>> {
        self.requests.lock().expect("lock requests").clone()
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn model(&self) -> &str {
        "scripted-test-model"
    }

    async fn chat(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.requests
            .lock()
            .expect("lock requests")
            .push(messages.to_vec());
        self.responses
            .lock()
            .expect("lock responses")
            .pop_front()
            .unwrap_or_else(|| Err(Error::llm("scripted provider ran out of responses")))
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let text = self.chat(messages, tools).await?.content;
        Ok(Box::new(futures::stream::iter([Ok(text)])))
    }
}

#[tokio::test]
async fn run_output_and_tool_call_record_json_round_trip() -> Result<()> {
    let llm = Arc::new(ScriptedProvider::new(vec![
        Ok(LlmResponse::text("")
            .with_tool_calls(vec![ToolCall::new(
                "call_rt_1",
                "record",
                r#"{"value":"hello"}"#,
            )])
            .with_finish_reason("tool_calls")
            .with_usage(Usage::new(12, 8))),
        Ok(LlmResponse::text("all done")
            .with_finish_reason("stop")
            .with_usage(Usage::new(20, 10))),
    ]));

    let tool = RecordingTool::new("record");
    let agent = Agent::new()
        .name("serde-agent")
        .llm_provider(llm)
        .tool(tool)
        .build()?;

    let output = agent
        .execute_with_run_id("do work", "run-roundtrip")
        .await?;

    let json = serde_json::to_string(&output)?;
    let decoded: RunOutput = serde_json::from_str(&json)?;

    assert_eq!(decoded.content, "all done");
    assert_eq!(decoded.finish_reason.as_deref(), Some("stop"));
    assert_eq!(decoded.iterations, 2);
    assert_eq!(decoded.usage, Some(Usage::new(32, 18)));
    assert_eq!(decoded.tool_calls.len(), 1);
    assert_eq!(decoded.tool_calls[0].id, "call_rt_1");
    assert_eq!(
        decoded.tool_calls[0].idempotency_key.as_deref(),
        Some("run-roundtrip-0-call_rt_1")
    );
    assert!(decoded.tool_calls[0].started);
    assert!(decoded.tool_calls[0].result.success);
    assert_eq!(decoded.tool_calls[0].arguments, json!({"value": "hello"}));

    // Backward-compatible deserialization when `idempotency_key` is omitted.
    let legacy_record_json = json!({
        "id": "legacy_1",
        "arguments": {"x": 1},
        "started": true,
        "result": {
            "name": "legacy_tool",
            "value": "ok",
            "success": true,
            "error": null
        }
    });
    let legacy: ToolCallRecord = serde_json::from_value(legacy_record_json)?;
    assert_eq!(legacy.id, "legacy_1");
    assert_eq!(legacy.idempotency_key, None);
    assert!(legacy.started);
    assert!(legacy.result.success);

    Ok(())
}

#[tokio::test]
async fn checkpoint_stores_round_trip_arc_blanket_and_path_traversal_resistance() -> Result<()> {
    // 1. Blanket Arc<dyn CheckpointStore> impl over InMemoryCheckpointStore.
    let mem: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let mut cp = RunCheckpoint::new("run-mem-1", "mem-agent");
    cp.step = 2;
    cp.messages = vec![Message::system("sys"), Message::user("hi")];
    cp.pending_tool_calls = vec![ToolCall::new("tc_1", "lookup", r#"{"q":"rust"}"#)];
    cp.usage = Some(Usage::new(10, 5));
    cp.status = CheckpointStatus::InProgress;

    assert!(mem.load("run-mem-1").await?.is_none());
    mem.save(&cp).await?;
    let loaded = mem.load("run-mem-1").await?.expect("saved checkpoint");
    assert_eq!(loaded.run_id, "run-mem-1");
    assert_eq!(loaded.agent_name, "mem-agent");
    assert_eq!(loaded.step, 2);
    assert_eq!(loaded.messages.len(), 2);
    assert_eq!(loaded.pending_tool_calls.len(), 1);
    assert_eq!(loaded.usage, Some(Usage::new(10, 5)));
    assert_eq!(loaded.status, CheckpointStatus::InProgress);

    mem.delete("run-mem-1").await?;
    assert!(mem.load("run-mem-1").await?.is_none());
    // Deleting again is a no-op.
    mem.delete("run-mem-1").await?;

    // 2. FileCheckpointStore round-trip + Arc<dyn CheckpointStore> + traversal resistance.
    let dir = TestDir::new("file-store");
    let nested_root = dir.0.join("nested").join("checkpoints");
    let file_store: Arc<dyn CheckpointStore> = Arc::new(FileCheckpointStore::with_dir(&nested_root));

    let malicious_id = "../../etc/passwd";
    let mut evil_cp = RunCheckpoint::new(malicious_id, "evil-test");
    evil_cp.step = 1;
    evil_cp.messages = vec![Message::user("payload")];
    evil_cp.final_text = Some("safe".to_string());
    evil_cp.status = CheckpointStatus::Completed;

    file_store.save(&evil_cp).await?;

    // Verify the file was created strictly inside `nested_root`, nowhere outside.
    let entries: Vec<_> = std::fs::read_dir(&nested_root)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    assert_eq!(entries.len(), 1, "expected exactly 1 checkpoint file");
    let canonical_root = std::fs::canonicalize(&nested_root)?;
    let canonical_file = std::fs::canonicalize(&entries[0])?;
    assert!(
        canonical_file.starts_with(&canonical_root),
        "checkpoint escaped dir: {} not under {}",
        canonical_file.display(),
        canonical_root.display()
    );
    assert!(
        !dir.0.join("passwd").exists() && !dir.0.join("etc").exists(),
        "path traversal created files outside checkpoint_dir"
    );

    // Reload through a fresh FileCheckpointStore instance.
    let fresh_store = FileCheckpointStore::with_dir(&nested_root);
    let reloaded = fresh_store
        .load(malicious_id)
        .await?
        .expect("reloaded malicious_id checkpoint");
    assert_eq!(reloaded.run_id, malicious_id);
    assert_eq!(reloaded.status, CheckpointStatus::Completed);
    assert_eq!(reloaded.final_text.as_deref(), Some("safe"));

    // Delete cleans up the file cleanly.
    file_store.delete(malicious_id).await?;
    assert!(fresh_store.load(malicious_id).await?.is_none());

    Ok(())
}

#[tokio::test]
async fn task_local_tool_context_and_idempotency_key_match_records() -> Result<()> {
    // Outside tool execution, task-local accessors return None.
    assert!(current_tool_context().is_none());
    assert!(current_idempotency_key().is_none());

    let llm = Arc::new(ScriptedProvider::new(vec![
        // Step 0: call custom Tool and #[tool] macro tool in the same step.
        Ok(LlmResponse::text("").with_tool_calls(vec![
            ToolCall::new("call_custom", "record", r#"{"value":"a"}"#),
            ToolCall::new("call_macro", "echo_idempotency_key", r#"{"label":"m"}"#),
        ])),
        // Step 1: call custom Tool again with a new tool_call_id.
        Ok(LlmResponse::text("").with_tool_calls(vec![ToolCall::new(
            "call_step1",
            "record",
            r#"{"value":"b"}"#,
        )])),
        Ok(LlmResponse::text("finished")),
    ]));

    let custom = Arc::new(RecordingTool::new("record"));
    let agent = Agent::new()
        .name("ctx-agent")
        .llm_provider(llm)
        .tool(Arc::clone(&custom))
        .tool(EchoIdempotencyKeyTool::new())
        .build()?;

    let output = agent
        .execute_with_run_id("run tools", "order-42")
        .await?;
    assert_eq!(output.content, "finished");
    assert_eq!(output.tool_calls.len(), 3);

    // Check custom tool contexts.
    let contexts = custom.seen_contexts.lock().expect("lock").clone();
    assert_eq!(contexts.len(), 2);
    assert_eq!(contexts[0].run_id, "order-42");
    assert_eq!(contexts[0].step, 0);
    assert_eq!(contexts[0].tool_call_id, "call_custom");
    assert_eq!(contexts[0].idempotency_key, "order-42-0-call_custom");

    assert_eq!(contexts[1].run_id, "order-42");
    assert_eq!(contexts[1].step, 1);
    assert_eq!(contexts[1].tool_call_id, "call_step1");
    assert_eq!(contexts[1].idempotency_key, "order-42-1-call_step1");

    // Check #[tool] macro received the deterministic key too.
    assert_eq!(
        output.tool_calls[1].result.value,
        json!("m:order-42-0-call_macro")
    );

    // Check ToolCallRecord.idempotency_key matches for all three records.
    assert_eq!(
        output.tool_calls[0].idempotency_key.as_deref(),
        Some("order-42-0-call_custom")
    );
    assert_eq!(
        output.tool_calls[1].idempotency_key.as_deref(),
        Some("order-42-0-call_macro")
    );
    assert_eq!(
        output.tool_calls[2].idempotency_key.as_deref(),
        Some("order-42-1-call_step1")
    );

    // Outside tool execution again, task-locals remain None.
    assert!(current_tool_context().is_none());
    assert!(current_idempotency_key().is_none());

    Ok(())
}

#[tokio::test]
async fn resume_after_mid_run_failure_skips_completed_step_and_caches_completed_run() -> Result<()> {
    let dir = TestDir::new("resume-mid-run");
    let store: Arc<dyn CheckpointStore> = Arc::new(FileCheckpointStore::with_dir(&dir.0));
    let step1_tool = Arc::new(RecordingTool::new("charge_card"));

    // Agent 1: Step 0 invokes `charge_card`, then Step 1 LLM fails with a transient server error.
    let llm1 = Arc::new(ScriptedProvider::new(vec![
        Ok(LlmResponse::text("")
            .with_tool_calls(vec![ToolCall::new(
                "call_charge",
                "charge_card",
                r#"{"value":"$10"}"#,
            )])
            .with_finish_reason("tool_calls")
            .with_usage(Usage::new(15, 7))),
        Err(LlmFailure::new(LlmErrorKind::Server, "upstream 503").into()),
    ]));

    let agent1 = Agent::new()
        .name("billing-agent")
        .instructions("Process payments carefully")
        .llm_provider(llm1.clone())
        .tool(Arc::clone(&step1_tool))
        .checkpoint_store(Arc::clone(&store))
        .build()?;

    let err = agent1
        .execute_with_run_id("charge customer", "run-billing-1")
        .await
        .expect_err("step 1 LLM failure must propagate");
    assert!(err.has_effects());
    assert_eq!(step1_tool.calls.load(Ordering::SeqCst), 1);

    // Checkpoint should be Failed at step 1 with completed_tool_calls = [call_charge] and no pending calls.
    let failed_cp = store
        .load("run-billing-1")
        .await?
        .expect("Failed checkpoint saved");
    assert_eq!(failed_cp.status, CheckpointStatus::Failed);
    assert_eq!(failed_cp.step, 1);
    assert!(failed_cp.pending_tool_calls.is_empty());
    assert_eq!(failed_cp.completed_tool_calls.len(), 1);
    assert_eq!(
        failed_cp.completed_tool_calls[0].idempotency_key.as_deref(),
        Some("run-billing-1-0-call_charge")
    );

    // Agent 2: Brand-new Agent with a fresh provider & same checkpoint store resumes from step 1.
    let llm2 = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text(
        "Payment confirmed!",
    )
    .with_finish_reason("stop")
    .with_usage(Usage::new(25, 11)))]));

    let agent2 = Agent::new()
        .name("billing-agent")
        .instructions("Process payments carefully")
        .llm_provider(llm2.clone())
        .tool(Arc::clone(&step1_tool))
        .checkpoint_store(Arc::clone(&store))
        .build()?;

    let resumed = agent2.resume_run("run-billing-1").await?;
    assert_eq!(resumed.content, "Payment confirmed!");
    assert_eq!(resumed.iterations, 2);
    assert_eq!(resumed.usage, Some(Usage::new(40, 18)));
    assert_eq!(resumed.tool_calls.len(), 1);
    assert_eq!(
        resumed.tool_calls[0].idempotency_key.as_deref(),
        Some("run-billing-1-0-call_charge")
    );
    // CRITICAL: Step 0 tool was NOT called a second time!
    assert_eq!(step1_tool.calls.load(Ordering::SeqCst), 1);
    assert_eq!(llm2.call_count(), 1);
    // Verify the resumed LLM request contained the prior assistant tool call & tool result.
    let sent = &llm2.requests()[0];
    assert!(sent.iter().any(|m| m.role == Role::Tool && m.tool_call_id.as_deref() == Some("call_charge")));

    // Checkpoint is now Completed with final_text.
    let done_cp = store
        .load("run-billing-1")
        .await?
        .expect("Completed checkpoint saved");
    assert_eq!(done_cp.status, CheckpointStatus::Completed);
    assert_eq!(done_cp.final_text.as_deref(), Some("Payment confirmed!"));

    // Resuming an already-Completed run returns the cached output with ZERO LLM or tool calls.
    let llm3 = Arc::new(ScriptedProvider::new(vec![]));
    let agent3 = Agent::new()
        .name("billing-agent")
        .llm_provider(llm3.clone())
        .tool(Arc::clone(&step1_tool))
        .checkpoint_store(Arc::clone(&store))
        .build()?;

    let cached = agent3.resume_run("run-billing-1").await?;
    assert_eq!(cached.content, "Payment confirmed!");
    assert_eq!(cached.usage, Some(Usage::new(40, 18)));
    assert_eq!(cached.tool_calls.len(), 1);
    assert_eq!(llm3.call_count(), 0);
    assert_eq!(step1_tool.calls.load(Ordering::SeqCst), 1);

    Ok(())
}

#[tokio::test]
async fn resume_with_pending_tool_calls_uses_exact_same_deterministic_idempotency_key() -> Result<()> {
    let store: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let run_id = "crash-before-tool-99";
    let pending_call = ToolCall::new("call_pay_7", "charge_card", r#"{"value":"$50"}"#);

    // Simulate a crash right after the pre-tool checkpoint was saved at step 0,
    // before the tool could finish.
    let mut assistant_msg = Message::assistant("");
    assistant_msg.tool_calls = Some(vec![pending_call.clone()]);

    let mut cp = RunCheckpoint::new(run_id, "recovery-agent");
    cp.step = 0;
    cp.messages = vec![
        Message::system("You are a billing agent."),
        Message::user("Charge $50"),
        assistant_msg,
    ];
    cp.pending_tool_calls = vec![pending_call];
    cp.usage = Some(Usage::new(10, 4));
    cp.status = CheckpointStatus::InProgress;
    store.save(&cp).await?;

    let tool = Arc::new(RecordingTool::new("charge_card"));
    let llm = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text(
        "Charged $50 safely.",
    )
    .with_finish_reason("stop")
    .with_usage(Usage::new(20, 6)))]));

    let agent = Agent::new()
        .name("recovery-agent")
        .instructions("You are a billing agent.")
        .llm_provider(llm.clone())
        .tool(Arc::clone(&tool))
        .checkpoint_store(Arc::clone(&store))
        .build()?;

    let output = agent.resume_run(run_id).await?;
    assert_eq!(output.content, "Charged $50 safely.");
    assert_eq!(output.iterations, 2);
    assert_eq!(output.usage, Some(Usage::new(30, 10)));
    assert_eq!(tool.calls.load(Ordering::SeqCst), 1);
    assert_eq!(llm.call_count(), 1);

    // The pending tool MUST have executed with the exact deterministic key `{run_id}-0-call_pay_7`.
    let expected_key = format!("{run_id}-0-call_pay_7");
    let seen_keys = tool.seen_keys.lock().expect("lock keys").clone();
    assert_eq!(seen_keys, vec![expected_key.clone()]);
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(
        output.tool_calls[0].idempotency_key.as_deref(),
        Some(expected_key.as_str())
    );

    // Store is marked Completed with pending_tool_calls cleared.
    let final_cp = store.load(run_id).await?.expect("final checkpoint");
    assert_eq!(final_cp.status, CheckpointStatus::Completed);
    assert!(final_cp.pending_tool_calls.is_empty());
    assert_eq!(final_cp.final_text.as_deref(), Some("Charged $50 safely."));

    Ok(())
}

#[tokio::test]
async fn resume_run_validates_configuration_and_missing_checkpoints() -> Result<()> {
    let llm = Arc::new(MockLlmProvider::new());

    // Without checkpoint_store, resume_run returns Error::Config.
    let no_store_agent = Agent::new().llm_provider(llm.clone()).build()?;
    match no_store_agent.resume_run("run-1").await {
        Err(Error::Config(_)) => {}
        other => panic!("expected Error::Config without checkpoint_store, got {other:?}"),
    }

    // Blank run_id returns Error::Config on execute_with_run_id and resume_run.
    let store: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let agent = Agent::new()
        .llm_provider(llm)
        .checkpoint_store(Arc::clone(&store))
        .build()?;
    match agent.execute_with_run_id("hi", "   ").await {
        Err(Error::Config(_)) => {}
        other => panic!("expected Error::Config for blank run_id, got {other:?}"),
    }
    match agent.resume_run("").await {
        Err(Error::Config(_)) => {}
        other => panic!("expected Error::Config for blank resume_run id, got {other:?}"),
    }

    // Missing checkpoint returns Error::Agent and must NOT create a bogus Failed checkpoint.
    match agent.resume_run("does-not-exist").await {
        Err(Error::Agent(_)) => {}
        other => panic!("expected Error::Agent for missing checkpoint, got {other:?}"),
    }
    assert!(store.load("does-not-exist").await?.is_none());

    Ok(())
}

#[test]
fn file_checkpoint_store_works_without_tokio_runtime() -> Result<()> {
    let dir = TestDir::new("non-tokio");
    let store = FileCheckpointStore::with_dir(&dir.0);
    let mut cp = RunCheckpoint::new("sync-run-1", "sync-agent");
    cp.status = CheckpointStatus::Completed;
    cp.final_text = Some("ok-without-tokio".to_string());

    futures::executor::block_on(async {
        store.save(&cp).await?;
        let loaded = store.load("sync-run-1").await?.expect("loaded");
        assert_eq!(loaded.final_text.as_deref(), Some("ok-without-tokio"));
        store.delete("sync-run-1").await?;
        assert!(store.load("sync-run-1").await?.is_none());
        Ok(())
    })
}

#[tokio::test]
async fn resume_with_session_store_after_intervening_turn_does_not_duplicate_history() -> Result<()> {
    let session_store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let checkpoint_store: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let session_id = "shared-sess-1";
    let tool = Arc::new(RecordingTool::new("lookup"));

    // Turn 1: completes normally and persists [user("turn 1"), assistant("reply 1")].
    let llm_t1 = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text("reply 1"))]));
    let agent_t1 = Agent::new()
        .name("sess-agent")
        .session_id(session_id)
        .session_store(Arc::clone(&session_store))
        .checkpoint_store(Arc::clone(&checkpoint_store))
        .llm_provider(llm_t1)
        .build()?;
    assert_eq!(agent_t1.chat("turn 1").await?, "reply 1");

    // Turn 2: runs tool at step 0, then fails at step 1 LLM call, leaving a Failed checkpoint
    // with `turn_start = Some(3)` (after [system, user("turn 1"), assistant("reply 1")]).
    let llm_t2 = Arc::new(ScriptedProvider::new(vec![
        Ok(LlmResponse::text("").with_tool_calls(vec![ToolCall::new(
            "call_t2",
            "lookup",
            r#"{"value":"v"}"#,
        )])),
        Err(LlmFailure::new(LlmErrorKind::Server, "boom").into()),
    ]));
    let agent_t2 = Agent::new()
        .name("sess-agent")
        .session_id(session_id)
        .session_store(Arc::clone(&session_store))
        .checkpoint_store(Arc::clone(&checkpoint_store))
        .llm_provider(llm_t2)
        .tool(Arc::clone(&tool))
        .build()?;
    assert!(agent_t2
        .execute_with_run_id("turn 2", "run-turn-2")
        .await
        .is_err());

    let cp = checkpoint_store
        .load("run-turn-2")
        .await?
        .expect("saved Failed checkpoint");
    assert_eq!(cp.turn_start, Some(3));

    // Intervening Turn 1.5 commits into the SAME SessionStore before Turn 2 resumes.
    let llm_mid = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text(
        "mid reply",
    ))]));
    let agent_mid = Agent::new()
        .name("sess-agent")
        .session_id(session_id)
        .session_store(Arc::clone(&session_store))
        .llm_provider(llm_mid)
        .build()?;
    assert_eq!(agent_mid.chat("mid turn").await?, "mid reply");

    // Brand-new agent resumes Turn 2 with the same SessionStore & CheckpointStore.
    let llm_resume = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text("reply 2"))]));
    let agent_resume = Agent::new()
        .name("sess-agent")
        .session_id(session_id)
        .session_store(Arc::clone(&session_store))
        .checkpoint_store(Arc::clone(&checkpoint_store))
        .llm_provider(llm_resume)
        .tool(Arc::clone(&tool))
        .build()?;
    let out = agent_resume.resume_run("run-turn-2").await?;
    assert_eq!(out.content, "reply 2");

    // Verify neither Memory nor SessionStore duplicated Turn 1 history!
    let mem_history = agent_resume.history().await?;
    let turn1_user_count = mem_history
        .iter()
        .filter(|m| m.role == Role::User && m.content == "turn 1")
        .count();
    let turn1_asst_count = mem_history
        .iter()
        .filter(|m| m.role == Role::Assistant && m.content == "reply 1")
        .count();
    assert_eq!(turn1_user_count, 1, "turn 1 user duplicated in memory");
    assert_eq!(turn1_asst_count, 1, "turn 1 assistant duplicated in memory");

    let persisted = session_store.load(session_id).await?;
    let sess_turn1_user = persisted
        .messages
        .iter()
        .filter(|m| m.role == "user" && m.content == "turn 1")
        .count();
    let sess_turn1_asst = persisted
        .messages
        .iter()
        .filter(|m| m.role == "assistant" && m.content == "reply 1")
        .count();
    let sess_mid_user = persisted
        .messages
        .iter()
        .filter(|m| m.role == "user" && m.content == "mid turn")
        .count();
    let sess_turn2_user = persisted
        .messages
        .iter()
        .filter(|m| m.role == "user" && m.content == "turn 2")
        .count();
    assert_eq!(sess_turn1_user, 1, "turn 1 user duplicated in SessionStore");
    assert_eq!(sess_turn1_asst, 1, "turn 1 assistant duplicated in SessionStore");
    assert_eq!(sess_mid_user, 1, "mid turn missing in SessionStore");
    assert_eq!(sess_turn2_user, 1, "turn 2 missing in SessionStore");

    Ok(())
}

#[tokio::test]
async fn resume_with_pending_tools_at_max_iterations_fails_without_running_tools() -> Result<()> {
    let store: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let run_id = "over-budget-run";
    let pending = ToolCall::new("call_blocked", "charge_card", r#"{"value":"$99"}"#);
    let mut asst = Message::assistant("");
    asst.tool_calls = Some(vec![pending.clone()]);

    let mut cp = RunCheckpoint::new(run_id, "budget-agent");
    cp.step = 2;
    cp.messages = vec![Message::system("sys"), Message::user("go"), asst];
    cp.pending_tool_calls = vec![pending];
    cp.status = CheckpointStatus::InProgress;
    store.save(&cp).await?;

    let tool = Arc::new(RecordingTool::new("charge_card"));
    let llm = Arc::new(ScriptedProvider::new(vec![]));
    let agent = Agent::new()
        .name("budget-agent")
        .max_iterations(2)
        .llm_provider(llm.clone())
        .tool(Arc::clone(&tool))
        .checkpoint_store(Arc::clone(&store))
        .build()?;

    match agent.resume_run(run_id).await {
        Err(Error::MaxIterations(_)) => {}
        other => panic!("expected Error::MaxIterations, got {other:?}"),
    }
    assert_eq!(
        tool.calls.load(Ordering::SeqCst),
        0,
        "pending tool must NOT execute when step >= max_iterations"
    );
    assert_eq!(llm.call_count(), 0);
    // Pending tool calls are still preserved on the Failed checkpoint.
    let saved = store.load(run_id).await?.expect("checkpoint still present");
    assert_eq!(saved.status, CheckpointStatus::Failed);
    assert_eq!(saved.pending_tool_calls.len(), 1);

    Ok(())
}

/// CheckpointStore wrapper that rejects saving `CheckpointStatus::Completed` to
/// prove a Completed-save failure is not overwritten with `CheckpointStatus::Failed`.
struct FailOnCompletedStore {
    inner: InMemoryCheckpointStore,
    save_statuses: Mutex<Vec<CheckpointStatus>>,
}

impl FailOnCompletedStore {
    fn new() -> Self {
        Self {
            inner: InMemoryCheckpointStore::new(),
            save_statuses: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl CheckpointStore for FailOnCompletedStore {
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()> {
        self.save_statuses
            .lock()
            .expect("lock statuses")
            .push(checkpoint.status);
        if checkpoint.status == CheckpointStatus::Completed {
            return Err(Error::io("disk full on Completed save"));
        }
        self.inner.save(checkpoint).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>> {
        self.inner.load(run_id).await
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        self.inner.delete(run_id).await
    }
}

/// MemoryAdapter that fails on `store_turn` to simulate a commit failure.
struct FailingCommitMemory;

#[async_trait]
impl MemoryAdapter for FailingCommitMemory {
    async fn store_short_term(&self, _message: Message) -> Result<()> {
        Err(Error::memory("commit failed"))
    }
    async fn search_short_term(&self, _query: &str, _limit: usize) -> Result<Vec<Message>> {
        Ok(Vec::new())
    }
    async fn get_short_term(&self) -> Result<Vec<Message>> {
        Ok(Vec::new())
    }
    async fn clear_short_term(&self) -> Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn commit_or_completed_save_failure_does_not_corrupt_or_clobber_checkpoint() -> Result<()> {
    // 1. Completed-save failure must propagate cleanly WITHOUT writing a Failed checkpoint.
    let fail_completed = Arc::new(FailOnCompletedStore::new());
    let llm1 = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text("done"))]));
    let agent1 = Agent::new()
        .name("completed-fail-agent")
        .llm_provider(llm1)
        .checkpoint_store(Arc::clone(&fail_completed))
        .build()?;

    let err = agent1
        .execute_with_run_id("hello", "run-completed-fail")
        .await
        .expect_err("Completed save error must propagate");
    assert!(err.to_string().contains("disk full on Completed save"));
    let statuses = fail_completed.save_statuses.lock().expect("lock").clone();
    assert_eq!(
        statuses,
        vec![CheckpointStatus::Completed],
        "must not overwrite committed run with Failed after Completed save error"
    );
    // Memory already committed the turn cleanly.
    assert_eq!(agent1.history().await?.len(), 2);

    // 2. Commit failure must leave `state.messages` WITHOUT the final assistant message.
    let mem_store: Arc<dyn CheckpointStore> = Arc::new(InMemoryCheckpointStore::new());
    let llm2 = Arc::new(ScriptedProvider::new(vec![Ok(LlmResponse::text(
        "uncommitted answer",
    ))]));
    let agent2 = Agent::new()
        .name("commit-fail-agent")
        .with_memory(Memory::new(FailingCommitMemory, MemoryConfig::default()))
        .llm_provider(llm2)
        .checkpoint_store(Arc::clone(&mem_store))
        .build()?;

    assert!(agent2
        .execute_with_run_id("ask", "run-commit-fail")
        .await
        .is_err());
    let failed_cp = mem_store
        .load("run-commit-fail")
        .await?
        .expect("Failed checkpoint saved");
    assert_eq!(failed_cp.status, CheckpointStatus::Failed);
    assert_eq!(
        failed_cp.messages.last().map(|m| m.role),
        Some(Role::User),
        "Failed checkpoint after commit error must not end with final assistant answer"
    );

    Ok(())
}

#[tokio::test]
async fn sync_macro_tool_sees_current_idempotency_key() -> Result<()> {
    let llm = Arc::new(ScriptedProvider::new(vec![
        Ok(LlmResponse::text("").with_tool_calls(vec![ToolCall::new(
            "call_sync_1",
            "echo_sync_idempotency_key",
            r#"{"label":"ok"}"#,
        )])),
        Ok(LlmResponse::text("done")),
    ]));
    let agent = Agent::new()
        .name("sync-tool-agent")
        .llm_provider(llm)
        .tool(EchoSyncIdempotencyKeyTool::new())
        .build()?;

    let output = agent
        .execute_with_run_id("run sync tool", "sync-run-7")
        .await?;
    assert_eq!(output.content, "done");
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(
        output.tool_calls[0].result.value,
        json!("sync:ok:sync-run-7-0-call_sync_1")
    );
    assert_eq!(
        output.tool_calls[0].idempotency_key.as_deref(),
        Some("sync-run-7-0-call_sync_1")
    );

    Ok(())
}
