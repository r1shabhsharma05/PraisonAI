//! The agent loop: call the model, run the tools it asks for, repeat.
//!
//! There is one loop, [`Engine::run`]. `chat`, `start`, `run`, `execute` and
//! `execute_stream` all use it; they differ only in who watches the events.
//!
//! # Concurrency and history
//!
//! A run reads the history when it starts and stores its whole turn (user
//! message, tool calls, tool results, answer) when it succeeds. No lock is held
//! while the model or a tool works. Runs on one agent therefore never mix their
//! turns, do not wait for each other, and cannot deadlock, even when an agent is
//! a tool of itself. The price: overlapping runs do not see each other's turn,
//! and turns are stored in the order in which the runs finish.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use tokio::sync::RwLock;
use tokio::task::JoinSet;
use tracing::Instrument;

use super::controls::{self, Controls};
use super::events::{AgentEvent, Emitter, Progress, RunOutput, ToolCallRecord};
use super::{as_tool, AgentConfig};
use crate::checkpoint::{CheckpointStatus, CheckpointStore, RunCheckpoint};
use crate::context::complete_tool_turns;
use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::guardrails::GuardrailVerdict;
use crate::hooks::{HookEvent, HookInput, IS_REASONING};
use crate::llm::{
    forget_context, infer_provider_name, without_fence, ImageInput, LlmEvent, LlmProvider,
    LlmRequest, LlmResponse, Message, OutputSchema, Role, ToolCall, Usage,
};
use crate::memory::Memory;
use crate::session::{SessionMessage, SessionStore};
use crate::tools::{
    scope_tool_context, validate_tool_name, Tool, ToolDefinition, ToolExecutionContext,
    ToolRegistry, ToolResult,
};

/// How the tools of one reply are run.
#[derive(Debug, Clone)]
pub(super) struct ToolLimits {
    /// Most tools running at once within one reply.
    pub(super) max_parallel: usize,
    /// How long one tool may take.
    pub(super) timeout: Option<Duration>,
    /// Most characters of one tool result shown to the model.
    pub(super) output: usize,
}

impl Default for ToolLimits {
    fn default() -> Self {
        // The same defaults as the Python SDK's parallel tool executor.
        Self {
            max_parallel: 5,
            timeout: None,
            output: 16_000,
        }
    }
}

/// Optional persistent session attachment. Zero cost when `Engine.session` is `None`.
pub(super) struct SessionLink {
    pub(super) store: Arc<dyn SessionStore>,
    loaded: Arc<AtomicBool>,
    started: AtomicBool,
}

impl SessionLink {
    pub(super) fn new(store: Arc<dyn SessionStore>) -> Self {
        Self {
            store,
            loaded: Arc::new(AtomicBool::new(false)),
            started: AtomicBool::new(false),
        }
    }

    /// Restore prior session messages into memory once. Coordinated under the
    /// `memory` write lock so it cannot race with [`Agent::clear_memory`] or
    /// [`Engine::commit`].
    async fn ensure_loaded(&self, session_id: &str, memory: &Arc<RwLock<Memory>>) -> Result<()> {
        if self.loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let mem = Arc::clone(memory).write_owned().await;
        if self.loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        if !mem.history().await?.is_empty() {
            self.loaded.store(true, Ordering::Release);
            return Ok(());
        }
        let data = self.store.load(session_id).await?;
        if data.messages.is_empty() {
            self.loaded.store(true, Ordering::Release);
            return Ok(());
        }
        let max = mem.config().max_messages;
        let restored = complete_tool_turns(data.get_chat_history(Some(max)));
        let loaded = Arc::clone(&self.loaded);
        let restore = async move {
            if let Err(err) = mem.store_turn(restored).await {
                let _ = mem.clear().await;
                return Err(err);
            }
            loaded.store(true, Ordering::Release);
            Ok(())
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::spawn(restore)
                .await
                .map_err(|e| Error::memory(format!("restoring session failed: {e}")))??;
        } else {
            restore.await?;
        }
        Ok(())
    }
}

/// What a run needs. Shared by all runs of an agent.
pub(super) struct Engine {
    pub(super) id: String,
    pub(super) name: Cow<'static, str>,
    pub(super) instructions: Cow<'static, str>,
    pub(super) llm: Arc<dyn LlmProvider>,
    pub(super) tools: RwLock<ToolRegistry>,
    pub(super) memory: Arc<RwLock<Memory>>,
    pub(super) config: AgentConfig,
    pub(super) limits: ToolLimits,
    pub(super) controls: Controls,
    pub(super) session_id: Option<String>,
    pub(super) session: Option<SessionLink>,
    pub(super) checkpoint_store: Option<Arc<dyn CheckpointStore>>,
    /// For runs that bring none of their own.
    pub(super) output_schema: Option<Arc<OutputSchema>>,
}

/// Seams. Everything that inspects, changes or blocks a run belongs in
/// [`Controls`] and is called from these functions, not from the loop.
impl Engine {
    pub(super) fn session_id(&self) -> &str {
        self.session_id.as_deref().unwrap_or(&self.id)
    }

    pub(super) async fn ensure_session_loaded(&self) -> Result<()> {
        if let Some(session) = &self.session {
            session.ensure_loaded(self.session_id(), &self.memory).await?;
        }
        Ok(())
    }

    fn about(&self, event: HookEvent) -> HookInput {
        HookInput::new(event, self.session_id()).with_agent(self.name.as_ref())
    }

    /// Before a run: the prompt to use, or the answer to give without a run.
    async fn before_run(&self, prompt: String, output: &Progress) -> Result<Option<String>> {
        let event = HookEvent::BeforeAgent;
        let prompt = self
            .controls
            .check_text(event, || self.about(event), prompt)
            .await?;
        let checked = prompt.clone();
        // A prompt cannot be produced again, so there is no retry.
        let chain = &self.controls.input_guardrails;
        match controls::guard(chain, "input", prompt, usize::MAX).await? {
            GuardrailVerdict::Accept { content, ignored } => {
                output.lock().guardrail_failures.extend(ignored);
                self.controls
                    .check_replaced(event, || self.about(event), &checked, content)
                    .await
                    .map(Some)
            }
            GuardrailVerdict::Fallback { content, error } => {
                output.lock().guardrail_failures.push(error);
                let event = HookEvent::AfterAgent;
                let content = self
                    .controls
                    .check_replaced(event, || self.about(event), "", content)
                    .await?;
                output.lock().content = content;
                Ok(None)
            }
            GuardrailVerdict::Retry { error } | GuardrailVerdict::Reject { error } => {
                Err(Error::agent(error))
            }
        }
    }

    /// Before each model call. Returns what to send; the stored turn is not
    /// affected. The last `turn` messages are those of this run. An error ends it.
    async fn before_model<'a>(
        &self,
        messages: &'a [Message],
        tools: &[ToolDefinition],
        schema: Option<&OutputSchema>,
        turn: usize,
    ) -> Result<Cow<'a, [Message]>> {
        let about = || self.about(HookEvent::BeforeLlm);
        let controls = &self.controls;
        controls
            .check_request(about, messages, tools, schema, turn)
            .await
    }

    /// After each model reply, before it is used. May change its text and its
    /// reasoning, which is stored and sent again too. An error ends the run.
    async fn after_model(&self, reply: &mut LlmResponse) -> Result<()> {
        let event = HookEvent::AfterLlm;
        let about = || self.about(event);
        let text = std::mem::take(&mut reply.content);
        reply.content = self.controls.check_text(event, about, text).await?;
        if let Some(reasoning) = reply.reasoning_content.take().filter(|r| !r.is_empty()) {
            let about = || about().with_extra(IS_REASONING, true.into());
            let checked = self
                .controls
                .check_text(event, about, reasoning.clone())
                .await?;
            if checked != reasoning {
                // The calls can hold the original too.
                forget_context(&mut reply.tool_calls);
            }
            reply.reasoning_content = Some(checked);
        }
        Ok(())
    }

    /// Before a final answer is used: accept it, replace it, or have the model
    /// try again. An error ends the run.
    ///
    /// The schema comes first, so that guardrails and hooks are only bothered
    /// with answers that match, and again if one of them changed the answer.
    async fn before_answer(
        &self,
        answer: &str,
        schema: Option<&OutputSchema>,
        retries: usize,
        output: &Progress,
    ) -> Result<Answer> {
        if let Some(schema) = schema {
            let finish_reason = output.lock().finish_reason.clone();
            if is_cut(finish_reason.as_deref()) {
                // Asking again would most likely end in the same way.
                let problem = match finish_reason.as_deref() {
                    Some("content_filter") => {
                        "the provider's content filter stopped the JSON answer before its end"
                    }
                    _ => "the JSON answer was cut off at the token limit; raise max_tokens",
                };
                return Err(self.invalid_output(problem, answer, output));
            }
            if let Err(problem) = schema.validate(answer, false) {
                let shown = self.shown_problem(schema, answer, &problem);
                let is_last = output.lock().iterations >= self.config.max_iterations;
                if is_last || retries >= self.controls.output_guardrails.max_retries() {
                    return Err(self.invalid_output(shown, answer, output));
                }
                output.lock().guardrail_failures.push(shown);
                // Some servers ignore a schema instead of refusing it. Then the
                // model hears of it only here.
                let instruction = schema.instruction();
                return Ok(Answer::Retry(format!("{problem}\n{instruction}")));
            }
        }
        let chain = &self.controls.output_guardrails;
        let content = match controls::guard(chain, "answer", answer.to_string(), retries).await? {
            GuardrailVerdict::Accept { content, ignored } => {
                output.lock().guardrail_failures.extend(ignored);
                content
            }
            GuardrailVerdict::Fallback { content, error } => {
                output.lock().guardrail_failures.push(error);
                content
            }
            GuardrailVerdict::Retry { error } => {
                output.lock().guardrail_failures.push(error.clone());
                return Ok(Answer::Retry(error));
            }
            GuardrailVerdict::Reject { error } => return Err(Error::agent(error)),
        };
        let event = HookEvent::AfterAgent;
        let about = || self.about(event);
        let content = self.controls.check_text(event, about, content).await?;
        let content = self
            .controls
            .check_replaced(event, about, answer, content)
            .await?;
        if content != answer {
            self.check_replacement(schema, &content, output)?;
        }
        Ok(Answer::Use(content))
    }

    /// Check an answer that a guardrail or hook has made. The model cannot
    /// correct that, so there is no retry.
    fn check_replacement(
        &self,
        schema: Option<&OutputSchema>,
        answer: &str,
        output: &Progress,
    ) -> Result<()> {
        let hide_names = self.controls.checks_answers();
        let checked = schema.map_or(Ok(()), |schema| schema.validate(answer, hide_names));
        checked.map_err(|problem| {
            let problem = format!("a guardrail or hook replaced the answer: {problem}");
            self.invalid_output(problem, answer, output)
        })
    }

    /// `problem` as the caller may see it. Property names are part of the answer,
    /// so where answers are checked first, only the model is told all of them.
    fn shown_problem(&self, schema: &OutputSchema, answer: &str, problem: &str) -> String {
        let hidden = (self.controls.checks_answers())
            .then(|| schema.validate(answer, true).err())
            .flatten();
        hidden.unwrap_or_else(|| problem.to_string())
    }

    fn invalid_output(&self, problem: impl Into<String>, answer: &str, output: &Progress) -> Error {
        let mut run = output.lock().clone();
        run.content.clear();
        // What the checks of answers have not accepted is not shown.
        if !self.controls.checks_answers() {
            run.content = answer.to_string();
        }
        Error::InvalidOutput {
            problem: problem.into(),
            run: Box::new(run),
        }
    }

    /// Before a known tool runs with valid arguments. May change them, also when
    /// it denies the call: an error, which is reported to the model.
    async fn before_tool(
        &self,
        call: &ToolCall,
        version: u64,
        arguments: &mut Value,
        notes: &mut Vec<String>,
    ) -> Result<()> {
        let about = || self.about(HookEvent::BeforeTool);
        self.controls
            .check_call(about, (call.name(), version), arguments, notes)
            .await
    }

    /// After a tool ran, also if it failed. May change the result.
    async fn after_tool(
        &self,
        version: u64,
        arguments: &Value,
        result: &mut ToolResult,
        notes: &mut Vec<String>,
    ) {
        let about = || self.about(HookEvent::AfterTool);
        self.controls
            .check_result(about, version, arguments, result, notes)
            .await;
    }

    /// After a run failed.
    async fn on_error(&self, error: &Error) {
        let event = HookEvent::OnError;
        let about = || self.about(event).with_error(error.to_string());
        self.controls.observe(event, about).await;
    }
}

/// What to do with a final answer.
enum Answer {
    Use(String),
    /// Ask again and tell the model what was wrong.
    Retry(String),
}

/// Entry mode for [`Engine::run_mode`].
enum RunMode {
    Fresh {
        run_id: String,
        prompt: String,
        images: Vec<ImageInput>,
    },
    Resume {
        run_id: String,
    },
}

/// Mutable state of an in-flight agent loop, tracked for step checkpointing.
struct LoopState {
    run_id: String,
    step: usize,
    turn: usize,
    messages: Vec<Message>,
    pending_tool_calls: Vec<ToolCall>,
    completed: bool,
}

impl Engine {
    /// Run one turn. Dropping the returned future cancels it, including tools
    /// that are running, and leaves the history as it was. `schema`, if any, has
    /// passed its own check.
    pub(super) async fn run(
        self: Arc<Self>,
        prompt: String,
        images: Vec<ImageInput>,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: Progress,
    ) -> Result<RunOutput> {
        let run_id = uuid::Uuid::new_v4().to_string();
        self.run_with_id(run_id, prompt, images, schema, events, output)
            .await
    }

    /// Run one turn under a caller-provided `run_id`.
    pub(super) async fn run_with_id(
        self: Arc<Self>,
        run_id: String,
        prompt: String,
        images: Vec<ImageInput>,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: Progress,
    ) -> Result<RunOutput> {
        self.run_mode(
            RunMode::Fresh {
                run_id,
                prompt,
                images,
            },
            schema,
            events,
            output,
        )
        .await
    }

    /// Resume a previously checkpointed run by `run_id`.
    pub(super) async fn resume(
        self: Arc<Self>,
        run_id: String,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: Progress,
    ) -> Result<RunOutput> {
        self.run_mode(RunMode::Resume { run_id }, schema, events, output)
            .await
    }

    async fn run_mode(
        self: Arc<Self>,
        mode: RunMode,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: Progress,
    ) -> Result<RunOutput> {
        let model = self.llm.model();
        let provider_name = infer_provider_name(self.llm.as_ref(), model);
        let otel_name = format!("invoke_agent {}", self.name);
        let span = tracing::info_span!(
            "invoke_agent",
            otel.name = otel_name.as_str(),
            otel.kind = "internal",
            gen_ai.operation.name = "invoke_agent",
            gen_ai.agent.name = self.name.as_ref(),
            gen_ai.agent.id = self.id.as_str(),
            gen_ai.provider.name = provider_name,
            gen_ai.request.model = model,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            gen_ai.usage.output_tokens = tracing::field::Empty,
            gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
            gen_ai.usage.cache_creation.input_tokens = tracing::field::Empty,
            gen_ai.usage.reasoning.output_tokens = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            error.type = tracing::field::Empty,
        );
        let record_span = span.clone();
        async move {
            let mut cancel_guard = CancelGuard::new(record_span.clone());

            // Tools and the history commit run as Tokio tasks, which panic without
            // a runtime. Say so before any model call is paid for.
            if let Err(error) = tokio::runtime::Handle::try_current()
                .map_err(|_| Error::config("an agent must be run inside a Tokio runtime"))
            {
                cancel_guard.finish();
                record_span.record("otel.status_code", "ERROR");
                record_span.record("error.type", error_type_name(&error));
                return Err(error);
            }

            let engine = Arc::clone(&self);
            as_tool::within(&engine.id, async move {
                let run = match mode {
                    RunMode::Fresh {
                        run_id,
                        prompt,
                        images,
                    } => Arc::clone(&self)
                        .drive(run_id, prompt, images, schema, events, &output)
                        .await,
                    RunMode::Resume { run_id } => {
                        Arc::clone(&self)
                            .drive_resume(run_id, schema, events, &output)
                            .await
                    }
                };
                match run {
                    Ok(()) => {
                        cancel_guard.finish();
                        let run_output = output.take();
                        if let Some(usage) = run_output.usage.as_ref() {
                            record_usage(&record_span, usage);
                        }
                        record_span.record("otel.status_code", "OK");
                        Ok(run_output)
                    }
                    Err(error) => {
                        cancel_guard.finish();
                        let usage = output.lock().usage.clone();
                        if let Some(usage) = usage.as_ref() {
                            record_usage(&record_span, usage);
                        }
                        let error = output.interrupted(error);
                        record_span.record("otel.status_code", "ERROR");
                        record_span.record("error.type", error_type_name(&error));
                        self.on_error(&error).await;
                        Err(error)
                    }
                }
            })
            .await
        }
        .instrument(span)
        .await
    }

    async fn load_session_if_configured(&self) -> Result<()> {
        // Restore persisted session history once before running hooks or reading memory.
        if let Some(session) = &self.session {
            session
                .ensure_loaded(self.session_id(), &self.memory)
                .await?;
            if !session.started.swap(true, Ordering::AcqRel) {
                let event = HookEvent::SessionStart;
                self.controls.observe(event, || self.about(event)).await;
            }
        }
        Ok(())
    }

    async fn drive(
        self: Arc<Self>,
        run_id: String,
        prompt: String,
        images: Vec<ImageInput>,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: &Progress,
    ) -> Result<()> {
        let schema = schema.as_deref();
        self.load_session_if_configured().await?;

        let Some(prompt) = self.before_run(prompt, output).await? else {
            let content = output.lock().content.clone();
            self.check_replacement(schema, &content, output)?;
            emit_text(&events, &content).await;
            if self.checkpoint_store.is_some() {
                let state = LoopState {
                    run_id,
                    step: 0,
                    turn: 0,
                    messages: Vec::new(),
                    pending_tool_calls: Vec::new(),
                    completed: true,
                };
                self.save_checkpoint(&state, output, CheckpointStatus::Completed, Some(content))
                    .await?;
            }
            return Ok(());
        };

        // Everything that is sent. The part from `turn` on is stored at the end,
        // except `drafts`: rejected answers and what was said about them.
        let history = self.memory.read().await.history().await?;
        // With room for the prompt and the answer.
        let mut messages = Vec::with_capacity(history.len() + 3);
        messages.push(Message::system(self.instructions.as_ref()));
        messages.extend(complete_tool_turns(history));
        let turn = messages.len();
        messages.push(Message::user(prompt).with_images(images));

        let state = LoopState {
            run_id,
            step: 0,
            turn,
            messages,
            pending_tool_calls: Vec::new(),
            completed: false,
        };
        self.drive_loop(state, schema, &events, output).await
    }

    async fn drive_resume(
        self: Arc<Self>,
        run_id: String,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: &Progress,
    ) -> Result<()> {
        let store = self.checkpoint_store.as_ref().ok_or_else(|| {
            Error::config("cannot resume a run without a configured checkpoint_store")
        })?;
        let checkpoint = store
            .load(&run_id)
            .await?
            .ok_or_else(|| Error::agent(format!("no checkpoint found for run_id '{run_id}'")))?;

        if checkpoint.status == CheckpointStatus::Completed {
            let content = checkpoint.final_text.unwrap_or_default();
            {
                let mut out = output.lock();
                out.content = content.clone();
                out.usage = checkpoint.usage;
                out.iterations = checkpoint.step;
                out.tool_calls = checkpoint.completed_tool_calls;
            }
            emit_text(&events, &content).await;
            return Ok(());
        }

        self.load_session_if_configured().await?;

        let mut messages = checkpoint.messages;
        let inserted_system = messages.first().map(|m| m.role) != Some(Role::System);
        if inserted_system {
            messages.insert(0, Message::system(self.instructions.as_ref()));
        }
        let turn = match checkpoint.turn_start {
            Some(idx) => idx
                .saturating_add(usize::from(inserted_system))
                .min(messages.len()),
            None => {
                let history = complete_tool_turns(self.memory.read().await.history().await?);
                resumed_turn_start(&messages, &history)
            }
        };

        let has_pending = !checkpoint.pending_tool_calls.is_empty();
        {
            let mut out = output.lock();
            out.iterations = checkpoint.step.saturating_add(usize::from(has_pending));
            out.tool_calls = checkpoint.completed_tool_calls;
            out.usage = checkpoint.usage;
        }

        let state = LoopState {
            run_id,
            step: checkpoint.step,
            turn,
            messages,
            pending_tool_calls: checkpoint.pending_tool_calls,
            completed: false,
        };
        self.drive_loop(state, schema.as_deref(), &events, output)
            .await
    }

    async fn drive_loop(
        self: Arc<Self>,
        mut state: LoopState,
        schema: Option<&OutputSchema>,
        events: &Emitter,
        output: &Progress,
    ) -> Result<()> {
        let outcome = self
            .drive_loop_inner(&mut state, schema, events, output)
            .await;
        if outcome.is_err() && !state.completed {
            if let Some(store) = &self.checkpoint_store {
                let checkpoint =
                    self.build_checkpoint(&state, output, CheckpointStatus::Failed, None);
                if let Err(save_err) = store.save(&checkpoint).await {
                    tracing::warn!(
                        run_id = %state.run_id,
                        error = %save_err,
                        "failed to persist Failed checkpoint after run error"
                    );
                }
            }
        }
        outcome
    }

    async fn drive_loop_inner(
        self: &Arc<Self>,
        state: &mut LoopState,
        schema: Option<&OutputSchema>,
        events: &Emitter,
        output: &Progress,
    ) -> Result<()> {
        let mut drafts = Vec::new();
        let mut retries = 0;

        // Text that a check may still change or refuse is not shown before.
        let held = self.controls.holds_text() || schema.is_some();
        let checks_answers = self.controls.checks_answers() || schema.is_some();
        let use_stream = events.is_watched() && self.config.stream;

        // When resuming from a pre-tool checkpoint, finish ONLY the pending calls
        // at the saved `step` so their deterministic idempotency keys match exactly.
        if !state.pending_tool_calls.is_empty() {
            if state.step >= self.config.max_iterations {
                return Err(Error::MaxIterations(Box::new(output.lock().clone())));
            }
            let calls = with_unique_ids(std::mem::take(&mut state.pending_tool_calls));
            let assistant_idx = if state
                .messages
                .last()
                .is_some_and(|m| m.role == Role::Assistant && m.tool_calls.is_some())
            {
                state.messages.len() - 1
            } else {
                let asked: Vec<ToolCall> = {
                    let tools = self.tools.read().await;
                    calls.iter().map(|call| replay_form(call, &tools)).collect()
                };
                let mut answer = Message::assistant("");
                answer.tool_calls = Some(asked);
                state.messages.push(answer);
                state.messages.len() - 1
            };
            if self.checkpoint_store.is_some() {
                state.pending_tool_calls = calls.clone();
            }
            self.execute_tool_batch(calls, false, assistant_idx, state, events, output)
                .await;
            state.step += 1;
            state.pending_tool_calls.clear();
            self.save_checkpoint(state, output, CheckpointStatus::InProgress, None)
                .await?;
        }

        while output.lock().iterations < self.config.max_iterations {
            // Read each time: a tool may have added another one.
            let definitions = self
                .controls
                .filter_definitions(self.tools.read().await.definitions_shared());
            let native = schema.filter(|schema| {
                let tools = (!definitions.is_empty()).then_some(&definitions[..]);
                let request = LlmRequest::new(&state.messages, tools).with_output(schema);
                self.llm.supports_output_schema(&request)
            });
            if let Some(schema) = schema {
                if let Some(system) = state.messages.first_mut() {
                    system.content = self.instructions.as_ref().to_string();
                    if native.is_none() {
                        let instruction = schema.instruction();
                        system.content = format!("{}\n\n{instruction}", self.instructions);
                    }
                }
            }
            let in_turn = state.messages.len().saturating_sub(state.turn);
            let request = self.before_model(&state.messages, &definitions, native, in_turn);
            let request = request.await?;
            let mut reply = {
                let tools = (!definitions.is_empty()).then_some(&definitions[..]);
                let mut request = LlmRequest::new(&request, tools);
                request.output = native;
                let silent = Emitter::silent();
                let watcher = if held { &silent } else { events };
                self.call_model(request, watcher, use_stream).await?
            };
            drop(request);
            let was_cut = is_cut(reply.finish_reason.as_deref());
            {
                let mut output = output.lock();
                output.iterations += 1;
                add_usage(&mut output.usage, reply.usage.as_ref());
                output.finish_reason = reply.finish_reason.take();
            }
            self.after_model(&mut reply).await?;

            if reply.tool_calls.is_empty() {
                if schema.is_some() {
                    reply.content = without_fence(reply.content);
                }
                let answer = self.before_answer(&reply.content, schema, retries, output);
                match answer.await? {
                    Answer::Use(content) => {
                        if held {
                            emit_text(events, &content).await;
                        }
                        output.lock().content = content.clone();
                        // Providers reject an empty message, and once stored it
                        // would be part of every later request.
                        let mut final_answer = (!content.trim().is_empty()).then(|| {
                            // Checks of the answer do not see the reasoning,
                            // which may repeat what they took out.
                            let unchanged = content == reply.content;
                            let mut answer = Message::assistant(content.clone());
                            answer.reasoning_content =
                                reply.reasoning_content.filter(|_| unchanged);
                            answer
                        });
                        let first_draft = drafts.first().copied().unwrap_or(usize::MAX);
                        let mut stored: Vec<Message> = if self.checkpoint_store.is_some() {
                            state
                                .messages
                                .iter()
                                .enumerate()
                                .skip(state.turn)
                                .filter(|(index, _)| !drafts.contains(index))
                                .map(|(index, message)| {
                                    let mut message = message.clone();
                                    message.images.clear();
                                    if index > first_draft {
                                        forget_context(message.tool_calls.iter_mut().flatten());
                                    }
                                    message
                                })
                                .collect()
                        } else {
                            std::mem::take(&mut state.messages)
                                .into_iter()
                                .enumerate()
                                .skip(state.turn)
                                .filter(|(index, _)| !drafts.contains(index))
                                .map(|(index, mut message)| {
                                    message.images.clear();
                                    if index > first_draft {
                                        forget_context(message.tool_calls.iter_mut().flatten());
                                    }
                                    message
                                })
                                .collect()
                        };
                        if self.checkpoint_store.is_some() {
                            if let Some(answer) = &final_answer {
                                stored.push(answer.clone());
                            }
                        } else if let Some(answer) = final_answer.take() {
                            stored.push(answer);
                        }
                        // Commit BEFORE appending `final_answer` to `state.messages` so
                        // a commit failure leaves `state.messages` resumable.
                        self.commit(stored).await?;
                        if let Some(answer) = final_answer {
                            state.messages.push(answer);
                        }
                        state.step = output.lock().iterations;
                        state.pending_tool_calls.clear();
                        // Mark completed BEFORE persisting the Completed checkpoint so
                        // a checkpoint write failure propagates without overwriting the
                        // committed run with `CheckpointStatus::Failed`.
                        state.completed = true;
                        self.save_checkpoint(
                            state,
                            output,
                            CheckpointStatus::Completed,
                            Some(content),
                        )
                        .await?;
                        return Ok(());
                    }
                    Answer::Retry(error) => {
                        retries += 1;
                        state.step += 1;
                        if !reply.content.is_empty() {
                            drafts.push(state.messages.len());
                            state.messages.push(Message::assistant(reply.content));
                        }
                        drafts.push(state.messages.len());
                        state.messages.push(Message::user(format!(
                            "Your answer was not accepted: {error}\nAnswer again without this problem."
                        )));
                        continue;
                    }
                }
            }

            // Text beside tool calls is not an answer. Where answers are
            // checked it stays in the conversation and is not shown.
            if checks_answers {
                output.lock().content.clear();
            } else {
                if held {
                    emit_text(events, &reply.content).await;
                }
                output.lock().content = reply.content.clone();
            }

            let calls = with_unique_ids(reply.tool_calls);
            let asked: Vec<ToolCall> = {
                let tools = self.tools.read().await;
                calls.iter().map(|call| replay_form(call, &tools)).collect()
            };
            let mut answer = Message::assistant(reply.content);
            answer.tool_calls = Some(asked);
            answer.reasoning_content = reply.reasoning_content;
            state.messages.push(answer);
            let assistant_idx = state.messages.len() - 1;

            // Pre-tool checkpoint: persisted before running side-effecting tools.
            if self.checkpoint_store.is_some() && !was_cut {
                state.pending_tool_calls = calls.clone();
                self.save_checkpoint(state, output, CheckpointStatus::InProgress, None)
                    .await?;
            }

            self.execute_tool_batch(calls, was_cut, assistant_idx, state, events, output)
                .await;

            state.step += 1;
            state.pending_tool_calls.clear();

            // Post-tool checkpoint: records settled tool results and next step.
            self.save_checkpoint(state, output, CheckpointStatus::InProgress, None)
                .await?;
        }

        Err(Error::MaxIterations(Box::new(output.lock().clone())))
    }

    async fn execute_tool_batch(
        self: &Arc<Self>,
        calls: Vec<ToolCall>,
        was_cut: bool,
        assistant_idx: usize,
        state: &mut LoopState,
        events: &Emitter,
        output: &Progress,
    ) {
        let step = state.step;
        let run_id = &state.run_id;
        let first = {
            let records = &mut output.lock().tool_calls;
            let first = records.len();
            records.extend(calls.iter().map(|call| {
                let key = format!("{run_id}-{step}-{}", call.id);
                ToolCallRecord::pending(call, Some(key))
            }));
            first
        };
        let answers: Vec<Message> = futures::stream::iter(calls.into_iter().zip(first..))
            .map(|(call, index)| {
                let engine = Arc::clone(self);
                engine.call_tool(
                    call,
                    was_cut,
                    events.clone(),
                    output.clone(),
                    index,
                    state.run_id.clone(),
                    step,
                )
            })
            .buffered(self.limits.max_parallel)
            .collect()
            .await;

        if self.controls.has(HookEvent::BeforeTool) {
            let records = &output.lock().tool_calls[first..];
            if let Some(asked) = state
                .messages
                .get_mut(assistant_idx)
                .and_then(|msg| msg.tool_calls.as_mut())
            {
                for (call, record) in asked.iter_mut().zip(records) {
                    show_changed_arguments(call, &record.arguments);
                }
            }
        }
        state.messages.extend(answers);
    }

    fn build_checkpoint(
        &self,
        state: &LoopState,
        output: &Progress,
        status: CheckpointStatus,
        final_text: Option<String>,
    ) -> RunCheckpoint {
        let (completed_tool_calls, usage) = {
            let out = output.lock();
            (out.tool_calls.clone(), out.usage.clone())
        };
        let mut checkpoint = RunCheckpoint::new(&state.run_id, self.name.as_ref());
        checkpoint.step = state.step;
        checkpoint.turn_start = Some(state.turn);
        checkpoint.messages = state.messages.clone();
        checkpoint.pending_tool_calls = state.pending_tool_calls.clone();
        checkpoint.completed_tool_calls = completed_tool_calls;
        checkpoint.usage = usage;
        checkpoint.final_text = final_text;
        checkpoint.status = status;
        checkpoint
    }

    async fn save_checkpoint(
        &self,
        state: &LoopState,
        output: &Progress,
        status: CheckpointStatus,
        final_text: Option<String>,
    ) -> Result<()> {
        let Some(store) = &self.checkpoint_store else {
            return Ok(());
        };
        let checkpoint = self.build_checkpoint(state, output, status, final_text);
        store.save(&checkpoint).await
    }

    /// Get one model reply, passing its text on as it arrives if someone watches.
    async fn call_model(
        &self,
        request: LlmRequest<'_>,
        events: &Emitter,
        use_stream: bool,
    ) -> Result<LlmResponse> {
        let model = self.llm.model();
        let provider_name = infer_provider_name(self.llm.as_ref(), model);
        let otel_name = format!("chat {model}");
        let span = tracing::info_span!(
            "chat",
            otel.name = otel_name.as_str(),
            otel.kind = "client",
            gen_ai.operation.name = "chat",
            gen_ai.provider.name = provider_name,
            gen_ai.request.model = model,
            gen_ai.response.finish_reasons = tracing::field::Empty,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            gen_ai.usage.output_tokens = tracing::field::Empty,
            gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
            gen_ai.usage.cache_creation.input_tokens = tracing::field::Empty,
            gen_ai.usage.reasoning.output_tokens = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            error.type = tracing::field::Empty,
        );
        let record_span = span.clone();
        async move {
            let mut cancel_guard = CancelGuard::new(record_span.clone());
            let outcome = self.call_model_inner(request, events, use_stream).await;
            cancel_guard.finish();
            match &outcome {
                Ok(reply) => {
                    if let Some(reason) = reply.finish_reason.as_deref() {
                        record_span.record("gen_ai.response.finish_reasons", reason);
                    }
                    if let Some(usage) = reply.usage.as_ref() {
                        record_usage(&record_span, usage);
                    }
                    record_span.record("otel.status_code", "OK");
                }
                Err(error) => {
                    record_span.record("otel.status_code", "ERROR");
                    record_span.record("error.type", error_type_name(error));
                }
            }
            outcome
        }
        .instrument(span)
        .await
    }

    async fn call_model_inner(
        &self,
        request: LlmRequest<'_>,
        events: &Emitter,
        use_stream: bool,
    ) -> Result<LlmResponse> {
        if !use_stream {
            let reply = self.llm.respond(request).await?;
            emit_text(events, &reply.content).await;
            return Ok(reply);
        }

        let mut stream = self.llm.respond_events(request).await?;
        while let Some(event) = stream.next().await {
            match event? {
                LlmEvent::TextDelta(text) => events.emit(|| AgentEvent::TextDelta(text)).await,
                LlmEvent::Completed(reply) => return Ok(reply),
                // Calls are run from the complete reply, never from fragments.
                _ => {}
            }
        }
        Err(LlmFailure::new(
            LlmErrorKind::Connection,
            "the reply stream ended before the reply was complete",
        )
        .into())
    }

    /// Settle one tool call. Never fails: whatever goes wrong becomes the
    /// result, so that the model gets exactly one answer per call. Returns that
    /// answer and keeps the record of the call at `index` in `output` current.
    #[allow(clippy::too_many_arguments)]
    async fn call_tool(
        self: Arc<Self>,
        call: ToolCall,
        was_cut: bool,
        events: Emitter,
        output: Progress,
        index: usize,
        run_id: String,
        step: usize,
    ) -> Message {
        let tool_ctx = ToolExecutionContext::new(run_id, step, &call.id);
        let idempotency_key = tool_ctx.idempotency_key.clone();
        // What hooks want the model to read beside the result.
        let mut notes = Vec::new();
        let mut arguments = parse_arguments(call.arguments())
            .unwrap_or_else(|_| Value::String(call.arguments().to_string()));
        let prepared = self.prepare_tool(&call, was_cut, &mut arguments, &mut notes);
        let prepared = prepared.await;
        let started = prepared.is_ok();
        let result = match prepared {
            Ok((tool, version)) => {
                events
                    .emit(|| AgentEvent::ToolStarted {
                        id: call.id.clone(),
                        name: call.name().to_string(),
                        arguments: arguments.clone(),
                    })
                    .await;
                // Before it runs, as nothing may be left to say so afterwards.
                {
                    let record = &mut output.lock().tool_calls[index];
                    record.arguments = arguments.clone();
                    record.started = true;
                }
                let mut result = match self
                    .run_tool(&call, tool, arguments.clone(), tool_ctx)
                    .await
                {
                    Ok(value) => ToolResult::success(call.name(), value),
                    Err(error) => ToolResult::failure(call.name(), error.to_string()),
                };
                self.after_tool(version, &arguments, &mut result, &mut notes)
                    .await;
                result
            }
            Err(reason) => ToolResult::failure(call.name(), reason.to_string()),
        };

        let mut text = shortened(result_text(&result), self.limits.output);
        for note in notes {
            text.push_str("\n\n");
            text.push_str(&note);
        }
        let message = Message::tool(&call.id, text);
        output.lock().tool_calls[index] = ToolCallRecord {
            id: call.id,
            idempotency_key: Some(idempotency_key),
            arguments,
            started,
            result,
        };
        events
            .emit(|| AgentEvent::ToolFinished(output.lock().tool_calls[index].clone()))
            .await;
        message
    }

    /// Decide whether a call may run, and with what `arguments`. Returns the tool
    /// and which one of its name it is. An error says why not.
    async fn prepare_tool(
        &self,
        call: &ToolCall,
        was_cut: bool,
        arguments: &mut Value,
        notes: &mut Vec<String>,
    ) -> Result<(Arc<dyn Tool>, u64)> {
        if was_cut {
            self.controls.redact_refused(arguments);
            // Even arguments that parse may be incomplete, and calls may be missing.
            return Err(Error::tool(
                "the reply was cut off while calling tools, so none of its tools were run. \
                 Call again with fewer or shorter calls",
            ));
        }
        if let Some(reason) = self.controls.tool_denial_reason(call.name()) {
            self.controls.redact_refused(arguments);
            let mut name = Value::from(call.name());
            self.controls.redact_refused(&mut name);
            return Err(Error::tool(format!(
                "tool '{}' is not allowed by {reason}",
                name.as_str().unwrap_or_default()
            )));
        }
        // The lock is released before the tool runs, so tools may use the agent.
        let (tool, version) = {
            let tools = self.tools.read().await;
            match tools.get(call.name()) {
                // Under the same lock, so that the two belong together.
                Some(tool) => (tool, self.controls.gate.version(call.name())),
                None => {
                    self.controls.redact_refused(arguments);
                    let mut name = Value::from(call.name());
                    self.controls.redact_refused(&mut name);
                    return Err(unknown_tool(
                        name.as_str().unwrap_or_default(),
                        &tools,
                        &self.controls,
                    ));
                }
            }
        };
        if !arguments.is_object() {
            self.controls.redact_refused(arguments);
            // Says what is wrong, and quotes them.
            parse_arguments(arguments.as_str().unwrap_or_default())?;
            return Err(Error::tool(
                "the arguments are not a JSON object, so the tool was not run",
            ));
        }
        self.before_tool(call, version, arguments, notes).await?;
        Ok((tool, version))
    }

    /// Run a tool in its own task: a panic stays inside it, and a tool that
    /// blocks its thread does not hold up the others on a multi-thread runtime.
    async fn run_tool(
        &self,
        call: &ToolCall,
        tool: Arc<dyn Tool>,
        arguments: Value,
        tool_ctx: ToolExecutionContext,
    ) -> Result<Value> {
        let tool_name = call.name();
        let otel_name = format!("execute_tool {tool_name}");
        let span = tracing::info_span!(
            "execute_tool",
            otel.name = otel_name.as_str(),
            otel.kind = "internal",
            gen_ai.operation.name = "execute_tool",
            gen_ai.tool.name = tool_name,
            gen_ai.tool.call.id = call.id.as_str(),
            otel.status_code = tracing::field::Empty,
            error.type = tracing::field::Empty,
        );
        let record_span = span.clone();
        async move {
            let mut cancel_guard = CancelGuard::new(record_span.clone());

            // A JoinSet aborts its task when dropped, i.e. on timeout or cancellation.
            let mut task = JoinSet::new();
            let work = as_tool::carry(scope_tool_context(tool_ctx, async move {
                tool.execute(arguments).await
            }));
            task.spawn(crate::handoff::inherit_scope(work).instrument(record_span.clone()));

            let joined = match self.limits.timeout {
                Some(limit) => match tokio::time::timeout(limit, task.join_next()).await {
                    Ok(joined) => joined,
                    Err(_) => {
                        cancel_guard.finish();
                        record_span.record("otel.status_code", "ERROR");
                        record_span.record("error.type", "timeout");
                        return Err(Error::tool(format!(
                            "the tool timed out after {limit:?}; it may have done part of its work"
                        )));
                    }
                },
                None => task.join_next().await,
            };
            cancel_guard.finish();
            match joined {
                Some(Ok(Ok(value))) => {
                    record_span.record("otel.status_code", "OK");
                    Ok(value)
                }
                Some(Ok(Err(error))) => {
                    record_span.record("otel.status_code", "ERROR");
                    record_span.record("error.type", error_type_name(&error));
                    Err(error)
                }
                Some(Err(error)) if error.is_panic() => {
                    let panic = error.into_panic();
                    let detail = panic
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("no message");
                    record_span.record("otel.status_code", "ERROR");
                    record_span.record("error.type", "panic");
                    Err(Error::tool(format!("the tool panicked: {detail}")))
                }
                _ => {
                    record_span.record("otel.status_code", "ERROR");
                    record_span.record("error.type", "cancelled");
                    Err(Error::tool("the tool was stopped before it finished"))
                }
            }
        }
        .instrument(span)
        .await
    }

    /// Store a finished turn as one unit.
    ///
    /// A run cancelled while it waits for its turn to write stores nothing, so
    /// what is cleared afterwards stays cleared. Once writing has begun, all of
    /// it is stored. Only a memory backend that fails halfway can leave part of a
    /// turn; [`complete_tool_turns`] keeps that from breaking later runs.
    pub(super) async fn commit(&self, turn: Vec<Message>) -> Result<()> {
        let memory = Arc::clone(&self.memory).write_owned().await;
        if let Some(session) = &self.session {
            let store = Arc::clone(&session.store);
            let id = self.session_id().to_string();
            let name = self.name.as_ref().to_string();
            return tokio::spawn(async move {
                let entries: Vec<SessionMessage> =
                    turn.iter().map(SessionMessage::from).collect();
                let mut previous: Option<(bool, Vec<SessionMessage>, Option<String>, String)> = None;
                if !entries.is_empty() {
                    let existed = store.exists(&id).await;
                    let snapshot = Arc::new(std::sync::Mutex::new(None));
                    let snapshot_ref = Arc::clone(&snapshot);
                    store
                        .update(
                            &id,
                            Box::new(move |data| {
                                let snap = (
                                    existed,
                                    data.messages.clone(),
                                    data.agent_name.clone(),
                                    data.updated_at.clone(),
                                );
                                *snapshot_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                                    Some(snap);
                                if data.agent_name.is_none() {
                                    data.agent_name = Some(name);
                                }
                                for entry in entries {
                                    data.add_message(entry);
                                }
                            }),
                        )
                        .await?;
                    previous = snapshot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                }
                if let Err(mem_err) = memory.store_turn(turn).await {
                    if let Some((existed, prev_messages, prev_agent, prev_updated)) = previous {
                        let rollback = if !existed {
                            store.delete(&id).await
                        } else {
                            store
                                .update(
                                    &id,
                                    Box::new(move |data| {
                                        data.messages = prev_messages;
                                        data.agent_name = prev_agent;
                                        data.updated_at = prev_updated;
                                    }),
                                )
                                .await
                                .map(|_| ())
                        };
                        if let Err(rb_err) = rollback {
                            tracing::warn!(
                                error = %rb_err,
                                "failed to roll back session store after memory store_turn error"
                            );
                        }
                    }
                    return Err(mem_err);
                }
                Ok(())
            })
            .await
            .map_err(|e| Error::memory(format!("storing the turn failed: {e}")))?;
        }
        let mut storing = Box::pin(async move { memory.store_turn(turn).await });
        // In-process memory finishes at once. Only a store that has to wait can
        // be cancelled halfway, and only that is worth a task of its own.
        if let std::task::Poll::Ready(stored) = futures::poll!(&mut storing) {
            return stored;
        }
        tokio::spawn(storing)
            .await
            .map_err(|e| Error::memory(format!("storing the turn failed: {e}")))?
    }
}

/// Records `otel.status_code = "ERROR"` and `error.type = "cancelled"` if an
/// instrumented future is dropped before completing.
struct CancelGuard {
    span: tracing::Span,
    finished: bool,
}

impl CancelGuard {
    fn new(span: tracing::Span) -> Self {
        Self {
            span,
            finished: false,
        }
    }

    fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.span.record("otel.status_code", "ERROR");
            self.span.record("error.type", "cancelled");
        }
    }
}

fn record_usage(span: &tracing::Span, usage: &Usage) {
    span.record("gen_ai.usage.input_tokens", u64::from(usage.prompt_tokens));
    span.record(
        "gen_ai.usage.output_tokens",
        u64::from(usage.completion_tokens),
    );
    if let Some(cached) = usage.cached_tokens {
        span.record("gen_ai.usage.cache_read.input_tokens", u64::from(cached));
    }
    if let Some(created) = usage.cache_creation_tokens {
        span.record(
            "gen_ai.usage.cache_creation.input_tokens",
            u64::from(created),
        );
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        span.record(
            "gen_ai.usage.reasoning.output_tokens",
            u64::from(reasoning),
        );
    }
}

/// Coarse static error category for the `error.type` span attribute. Never
/// includes raw error messages, user text, tool payloads, or secrets.
fn error_type_name(error: &Error) -> &'static str {
    match error {
        Error::Agent(_) => "agent",
        Error::MaxIterations(_) => "max_iterations",
        Error::InvalidOutput { .. } => "invalid_output",
        Error::RunInterrupted { source, .. } | Error::WithContext { source, .. } => {
            error_type_name(source)
        }
        Error::Tool(_) => "tool",
        Error::Llm(_) => "llm",
        Error::LlmFailure(failure) => match failure.kind {
            LlmErrorKind::Timeout => "timeout",
            _ => "llm",
        },
        Error::Unsupported(_) => "unsupported",
        Error::Memory(_) => "memory",
        Error::Workflow(_) | Error::AgentFailures(_) => "workflow",
        Error::Handoff(crate::handoff::HandoffError::Timeout { .. }) => "timeout",
        Error::Handoff(_) => "handoff",
        Error::Config(_) => "config",
        Error::Embedding(_) => "embedding",
        Error::Serialization(_) => "serialization",
        Error::Yaml(_) => "yaml",
        Error::Http(err) if err.is_timeout() => "timeout",
        Error::Http(_) => "http",
        Error::Io(err) if err.kind() == std::io::ErrorKind::TimedOut => "timeout",
        Error::Io(_) => "io",
    }
}

/// Determine the starting index of the current turn when resuming `messages`
/// against an agent's existing `history` (assuming `messages[0]` is `System`).
fn resumed_turn_start(messages: &[Message], history: &[Message]) -> usize {
    let Some(body) = messages.get(1..) else {
        return messages.len();
    };
    if !history.is_empty()
        && body.len() >= history.len()
        && body.iter().zip(history.iter()).all(|(a, b)| {
            a.role == b.role && a.content == b.content && a.tool_call_id == b.tool_call_id
        })
    {
        1 + history.len()
    } else {
        1
    }
}

/// Whether the provider stopped the reply before the model was done.
pub(crate) fn is_cut(finish_reason: Option<&str>) -> bool {
    matches!(
        finish_reason,
        Some("length" | "max_tokens" | "content_filter")
    )
}

fn add_opt(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.saturating_add(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn add_usage(total: &mut Option<Usage>, usage: Option<&Usage>) {
    if let Some(usage) = usage {
        let total = total.get_or_insert_with(Usage::default);
        total.prompt_tokens = total.prompt_tokens.saturating_add(usage.prompt_tokens);
        total.completion_tokens = total
            .completion_tokens
            .saturating_add(usage.completion_tokens);
        total.total_tokens = total.total_tokens.saturating_add(usage.total_tokens);
        total.cached_tokens = add_opt(total.cached_tokens, usage.cached_tokens);
        total.cache_creation_tokens =
            add_opt(total.cache_creation_tokens, usage.cache_creation_tokens);
        total.reasoning_tokens = add_opt(total.reasoning_tokens, usage.reasoning_tokens);
    }
}

/// Parse tool arguments. Models send an empty string for "no arguments".
fn parse_arguments(raw: &str) -> Result<Value> {
    if raw.trim().is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    let problem = match serde_json::from_str(raw) {
        Ok(value @ Value::Object(_)) => return Ok(value),
        Ok(_) => "not a JSON object".to_string(),
        Err(error) => format!("not valid JSON ({error})"),
    };
    let received: String = raw.chars().take(200).collect();
    Err(Error::tool(format!(
        "the arguments are {problem}, so the tool was not run. \
         Call it again with a JSON object. Received: {received}"
    )))
}

/// The call as it is sent back to the provider. Some reject a conversation
/// whose tool arguments are not JSON, or whose tool names they would not accept
/// in a definition (models make up names like `multi_tool_use.parallel`). That
/// would make the bad call fatal; the tool message tells the model what was
/// wrong with it.
fn replay_form(call: &ToolCall, tools: &ToolRegistry) -> ToolCall {
    let mut call = call.clone();
    if !tools.has(call.name()) && validate_tool_name(call.name()).is_err() {
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        let name = call.name().chars().take(64);
        call.function.name = name.map(|c| if allowed(c) { c } else { '_' }).collect();
    }
    if call.arguments().trim().is_empty() || parse_arguments(call.arguments()).is_err() {
        call.function.arguments = "{}".to_string();
    }
    call
}

/// Give calls with a missing or repeated ID a new one, because results are
/// matched to calls by ID.
fn with_unique_ids(mut calls: Vec<ToolCall>) -> Vec<ToolCall> {
    let mut seen = HashSet::new();
    for call in &mut calls {
        if call.id.trim().is_empty() || !seen.insert(call.id.clone()) {
            call.id = format!("call_{}", uuid::Uuid::new_v4().simple());
        }
    }
    calls
}

fn unknown_tool(name: &str, tools: &ToolRegistry, controls: &Controls) -> Error {
    let mut available: Vec<&str> = tools
        .list()
        .into_iter()
        .filter(|tool| controls.is_tool_allowed(tool))
        .collect();
    available.sort_unstable();
    Error::tool(format!(
        "there is no tool named '{name}'. Available tools: {}",
        if available.is_empty() {
            "none".to_string()
        } else {
            available.join(", ")
        }
    ))
}

/// What the model reads as the result of a call.
fn result_text(result: &ToolResult) -> String {
    if result.success {
        result.value.to_string()
    } else {
        format!(
            "Error: {}",
            result.error.as_deref().unwrap_or("unknown error")
        )
    }
}

/// Cut the middle out of a long result: the start says what it is, and errors
/// and totals tend to be at the end.
fn shortened(text: String, limit: usize) -> String {
    // Bytes are never fewer than characters, so most results skip the count.
    if text.len() <= limit {
        return text;
    }
    let total = text.chars().count();
    if total <= limit {
        return text;
    }
    let tail = limit / 4;
    let at = |chars: usize| {
        text.char_indices()
            .nth(chars)
            .map_or(text.len(), |(i, _)| i)
    };
    let (head_end, tail_start) = (at(limit - tail), at(total - tail));
    format!(
        "{}\n[... {} characters left out ...]\n{}",
        &text[..head_end],
        total - limit,
        &text[tail_start..]
    )
}

/// Make a call in the conversation show the arguments it ran with. Otherwise
/// the model would see a result that does not match its call, and what a hook
/// redacted would stay in the history.
fn show_changed_arguments(call: &mut ToolCall, used: &Value) {
    let changed = parse_arguments(call.arguments()).is_ok_and(|asked| asked != *used);
    if changed && used.is_object() {
        call.function.arguments = used.to_string();
    }
}

async fn emit_text(events: &Emitter, text: &str) {
    if !text.is_empty() {
        events
            .emit(|| AgentEvent::TextDelta(text.to_string()))
            .await;
    }
}

#[cfg(test)]
mod shorten_tests {
    use super::{add_usage, shortened};
    use crate::llm::Usage;

    #[test]
    fn long_results_keep_their_start_and_end() {
        assert_eq!(shortened("short".into(), 8), "short");
        // Eight characters, more than eight bytes.
        assert_eq!(shortened("éééééééé".into(), 8), "éééééééé");
        assert_eq!(
            shortened("aéééééébbbbbyz".into(), 8),
            "aééééé\n[... 6 characters left out ...]\nyz"
        );
    }

    #[test]
    fn add_usage_accumulates_optional_token_fields_without_losing_none() {
        let mut total = None;
        // None + None preserves None on optional fields.
        add_usage(&mut total, Some(&Usage::new(10, 5)));
        let u = total.as_ref().unwrap();
        assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (10, 5, 15));
        assert_eq!(u.cached_tokens, None);
        assert_eq!(u.cache_creation_tokens, None);
        assert_eq!(u.reasoning_tokens, None);

        // None + Some(b) = Some(b).
        let second = Usage::new(20, 10)
            .with_cached_tokens(12)
            .with_cache_creation_tokens(4)
            .with_reasoning_tokens(6);
        add_usage(&mut total, Some(&second));
        let u = total.as_ref().unwrap();
        assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (30, 15, 45));
        assert_eq!(u.cached_tokens, Some(12));
        assert_eq!(u.cache_creation_tokens, Some(4));
        assert_eq!(u.reasoning_tokens, Some(6));

        // Some(a) + None = Some(a).
        add_usage(&mut total, Some(&Usage::new(5, 2)));
        let u = total.as_ref().unwrap();
        assert_eq!(u.cached_tokens, Some(12));
        assert_eq!(u.cache_creation_tokens, Some(4));
        assert_eq!(u.reasoning_tokens, Some(6));

        // Some(a) + Some(b) = Some(a.saturating_add(b)).
        let overflow = Usage::new(1, 1)
            .with_cached_tokens(u32::MAX)
            .with_cache_creation_tokens(10)
            .with_reasoning_tokens(u32::MAX);
        add_usage(&mut total, Some(&overflow));
        let u = total.as_ref().unwrap();
        assert_eq!(u.cached_tokens, Some(u32::MAX));
        assert_eq!(u.cache_creation_tokens, Some(14));
        assert_eq!(u.reasoning_tokens, Some(u32::MAX));
    }
}
