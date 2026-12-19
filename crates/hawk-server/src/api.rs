use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use hawk_backend::{BackendSummary, UmaPlacementPlan};
use hawk_model::{sample_token, ModelConfig, Qwen4Engine, SamplingParams, StepTelemetry};
use hawk_tokenizer::{
    format_qwen4_hermes_prompt, parse_assistant_output, BpeTokenizer, ChatMessageInput,
    ReasoningEffort, ToolCallOutput, ToolDefinition,
};

pub struct ServerState {
    pub model_id: String,
    pub engine: Arc<Qwen4Engine>,
    pub tokenizer: Arc<BpeTokenizer>,
    pub inference_lock: Mutex<()>,
    pub api_key: Option<String>,
    pub total_requests: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/metrics", get(metrics_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> Result<(), StatusCode> {
    let Some(secret) = expected else {
        return Ok(());
    };
    let Some(auth) = headers.get("authorization").and_then(|h| h.to_str().ok()) else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if auth.strip_prefix("Bearer ").map(|t| t == secret).unwrap_or(false) {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    model_id: String,
    architecture: String,
    context_length: usize,
    ple_active: bool,
}

async fn health_handler(State(state): State<Arc<ServerState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        engine: "hawk-llm",
        model_id: state.model_id.clone(),
        architecture: format!("{:?}", state.engine.config.architecture),
        context_length: state.engine.config.runtime_context_length,
        ple_active: state.engine.ple.is_active(),
    })
}

#[derive(Serialize)]
struct MetricsResponse {
    model_id: String,
    config: ModelConfig,
    backend: BackendSummary,
    uma_plan: UmaPlacementPlan,
    total_requests: u64,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
}

async fn metrics_handler(State(state): State<Arc<ServerState>>) -> Json<MetricsResponse> {
    Json(MetricsResponse {
        model_id: state.model_id.clone(),
        config: state.engine.config.clone(),
        backend: state.engine.backend.summary(),
        uma_plan: state.engine.uma_plan.clone(),
        total_requests: state.total_requests.load(Ordering::Relaxed),
        total_prompt_tokens: state.total_prompt_tokens.load(Ordering::Relaxed),
        total_completion_tokens: state.total_completion_tokens.load(Ordering::Relaxed),
    })
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    context_length: usize,
    supports_tool_calling: bool,
    supports_reasoning_effort: bool,
}

async fn models_handler(
    headers: HeaderMap,
    State(state): State<Arc<ServerState>>,
) -> Result<Json<ModelsListResponse>, StatusCode> {
    check_auth(&headers, &state.api_key)?;
    Ok(Json(ModelsListResponse {
        object: "list",
        data: vec![ModelCard {
            id: state.model_id.clone(),
            object: "model",
            created: unix_timestamp(),
            owned_by: "hawk-llm-local",
            context_length: state.engine.config.runtime_context_length,
            supports_tool_calling: true,
            supports_reasoning_effort: true,
        }],
    }))
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessageInput>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Debug, Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantMessage,
    finish_reason: String,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallOutput>>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Timings {
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_per_sec: f64,
    routed_experts_invoked: usize,
    ple_lookups: usize,
}

async fn chat_completions_handler(
    headers: HeaderMap,
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if let Err(code) = check_auth(&headers, &state.api_key) {
        return code.into_response();
    }

    state.total_requests.fetch_add(1, Ordering::Relaxed);
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let effort = req
        .reasoning_effort
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.reasoning_effort))
        .unwrap_or(ReasoningEffort::High);

    let effective_tools = match req.tool_choice.as_ref().and_then(|v| v.as_str()) {
        Some("none") => None,
        _ => req.tools.as_deref(),
    };
    let prompt = format_qwen4_hermes_prompt(&req.messages, effective_tools, effort);
    let prompt_tokens = state.tokenizer.encode(&prompt);
    let prompt_len = prompt_tokens.len();
    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(512)
        .min(state.engine.config.runtime_context_length.saturating_sub(prompt_len).max(1));

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.9),
        top_k: req.top_k.unwrap_or(40),
        min_p: req.min_p.unwrap_or(0.05),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.05),
        seed: req.seed.unwrap_or(42),
    };
    let stop_seqs = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let started_inside_think = effort != ReasoningEffort::Off;
    let stream_mode = req.stream.unwrap_or(false);

    let _guard = state.inference_lock.lock().await;
    let engine = state.engine.clone();
    let tokenizer = state.tokenizer.clone();

    let gen_result = tokio::task::spawn_blocking(move || {
        run_generation(&engine, &tokenizer, &prompt_tokens, max_new, &sampling, &stop_seqs)
    })
    .await;

    let (generated_text, completion_tokens, hit_length, telemetry) = match gen_result {
        Ok(Ok(res)) => res,
        Ok(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": { "message": e.to_string(), "type": "engine_error" } })),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": { "message": e.to_string(), "type": "task_panic" } })),
            )
                .into_response();
        }
    };

    state
        .total_prompt_tokens
        .fetch_add(prompt_len as u64, Ordering::Relaxed);
    state
        .total_completion_tokens
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);

    let parsed = parse_assistant_output(&generated_text, started_inside_think);
    let has_tools = !parsed.tool_calls.is_empty();
    let finish_reason = if has_tools {
        "tool_calls".to_owned()
    } else if hit_length {
        "length".to_owned()
    } else {
        "stop".to_owned()
    };

    let completion_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..20]);
    let created = unix_timestamp();

    if stream_mode {
        // Build clean OpenAI SSE stream with reasoning_content, content, and parallel tool_calls deltas
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();

        // Role announcement chunk
        events.push(sse_chunk(&completion_id, created, &model_name, serde_json::json!({
            "role": "assistant"
        }), None));

        if let Some(rc) = parsed.reasoning_content {
            events.push(sse_chunk(&completion_id, created, &model_name, serde_json::json!({
                "reasoning_content": rc
            }), None));
        }
        if let Some(txt) = parsed.content {
            events.push(sse_chunk(&completion_id, created, &model_name, serde_json::json!({
                "content": txt
            }), None));
        }
        if has_tools {
            for (idx, tc) in parsed.tool_calls.iter().enumerate() {
                events.push(sse_chunk(&completion_id, created, &model_name, serde_json::json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": tc.kind,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }]
                }), None));
            }
        }

        // Final finish_reason + usage chunk
        let final_payload = serde_json::json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens
            }
        });
        events.push(Ok(Event::default().data(final_payload.to_string())));
        events.push(Ok(Event::default().data("[DONE]")));

        return Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: parsed.content,
                reasoning_content: parsed.reasoning_content,
                tool_calls: if has_tools {
                    Some(parsed.tool_calls)
                } else {
                    None
                },
            },
            finish_reason,
        }],
        usage: Usage {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
        },
        timings: Timings {
            prefill_ms: telemetry.prefill_ms,
            decode_ms: telemetry.decode_ms,
            decode_tok_per_sec: telemetry.decode_tok_per_sec(),
            routed_experts_invoked: telemetry.routed_experts_invoked,
            ple_lookups: telemetry.ple_lookups,
        },
    };
    Json(resp).into_response()
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

async fn completions_handler(
    headers: HeaderMap,
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    if let Err(code) = check_auth(&headers, &state.api_key) {
        return code.into_response();
    }
    let prompt_tokens = state.tokenizer.encode(&req.prompt);
    let prompt_len = prompt_tokens.len();
    let max_new = req.max_tokens.unwrap_or(128);
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        seed: req.seed.unwrap_or(42),
        ..Default::default()
    };

    let _guard = state.inference_lock.lock().await;
    let engine = state.engine.clone();
    let tokenizer = state.tokenizer.clone();
    let res = tokio::task::spawn_blocking(move || {
        run_generation(&engine, &tokenizer, &prompt_tokens, max_new, &sampling, &[])
    })
    .await;

    match res {
        Ok(Ok((text, comp_toks, hit_len, _))) => Json(serde_json::json!({
            "id": format!("cmpl-{}", &Uuid::new_v4().simple().to_string()[..16]),
            "object": "text_completion",
            "created": unix_timestamp(),
            "model": req.model.unwrap_or_else(|| state.model_id.clone()),
            "choices": [{
                "text": text,
                "index": 0,
                "finish_reason": if hit_len { "length" } else { "stop" }
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_len + comp_toks
            }
        }))
        .into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

fn sse_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Result<Event, Infallible> {
    let payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    });
    Ok(Event::default().data(payload.to_string()))
}

fn run_generation(
    engine: &Qwen4Engine,
    tokenizer: &BpeTokenizer,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingParams,
    stop_seqs: &[String],
) -> anyhow::Result<(String, usize, bool, StepTelemetry)> {
    let mut state = engine.create_state();
    let mut telemetry = StepTelemetry::default();
    let mut history = prompt_tokens.to_vec();
    let mut rng = sampling.seed;

    let mut logits = if prompt_tokens.is_empty() {
        engine.forward_token(tokenizer.bos_id, &mut state, Some(&mut telemetry))?
    } else {
        engine.prefill(prompt_tokens, &mut state, Some(&mut telemetry))?
    };

    let mut generated = String::new();
    let mut count = 0usize;
    let mut hit_length = true;

    for _ in 0..max_new_tokens {
        let next_tok = sample_token(&logits, sampling, &history, &mut rng);
        if tokenizer.is_stop_token(next_tok) {
            hit_length = false;
            break;
        }
        history.push(next_tok);
        let piece = tokenizer.decode_token(next_tok);
        generated.push_str(&piece);
        count += 1;

        if stop_seqs.iter().any(|s| !s.is_empty() && generated.ends_with(s)) {
            for s in stop_seqs {
                if !s.is_empty() && generated.ends_with(s) {
                    let trim_to = generated.len() - s.len();
                    generated.truncate(trim_to);
                    break;
                }
            }
            hit_length = false;
            break;
        }

        if count < max_new_tokens {
            logits = engine.forward_token(next_tok, &mut state, Some(&mut telemetry))?;
        }
    }

    Ok((generated, count, hit_length, telemetry))
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
