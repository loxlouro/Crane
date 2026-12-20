//! OpenAI-compatible API handlers.
//!
//! Endpoints:
//! - `POST /v1/chat/completions`
//! - `POST /v1/completions`
//! - `GET  /v1/models`
//! - `GET  /v1/models/:model_id`
//! - `POST /v1/tokenize`
//! - `POST /v1/detokenize`

use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::{
        IntoResponse, Json, Response,
        sse::{KeepAlive, Sse},
    },
};

use crate::engine::{EngineResponse, GenerationParams};
use crate::openai_api::*;
use crate::{AppState, make_error, now_epoch};

use super::sse;
use super::vlm;

// ─────────────────────────────────────────────────────────────
//  Chat Completions
// ─────────────────────────────────────────────────────────────

/// `POST /v1/chat/completions` — streaming and non-streaming.
///
/// # Errors
///
/// Returns an error response if the chat template fails to render the
/// messages, if tokenization fails, if no text engine is loaded, or if the
/// engine rejects the request (e.g. its queue is shutting down).
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    // If VLM model is loaded, delegate to VLM handler.
    if state.qwen3_5_vlm_tx.is_some() {
        return vlm::qwen3_5_vlm_chat_completions(state, req).await;
    }
    if state.minicpm_v_vlm_tx.is_some() {
        return vlm::minicpm_v_vlm_chat_completions(state, req).await;
    }
    if state.gemma4_vlm_tx.is_some() {
        return vlm::gemma4_vlm_chat_completions(state, req).await;
    }
    if state.vlm_tx.is_some() {
        return vlm::vlm_chat_completions(state, req).await;
    }

    // Apply chat template, forwarding the request's reasoning controls and
    // any tool specs.
    let thinking = crate::reasoning::ThinkingOptions::from_request(
        req.chat_template_kwargs.as_ref(),
        req.reasoning_effort.as_deref(),
    );
    // `tool_choice: "none"` means "expose no tools this turn", which for a
    // template-driven prompt is exactly the same as sending none.
    let suppressed = req
        .tool_choice
        .as_ref()
        .and_then(|c| c.as_str())
        .is_some_and(|c| c == "none");
    let tools = req.tools.as_deref().filter(|_| !suppressed);
    let opts = crate::chat_template::RenderOptions { thinking, tools };
    let formatted = state
        .chat_template
        .apply_with(&req.messages, &opts)
        .map_err(|e| {
            make_error(
                StatusCode::BAD_REQUEST,
                &format!("Chat template failed: {e}"),
            )
        })?;

    // Tokenize.
    let input_ids = state
        .tokenizer
        .encode(formatted.as_str(), true)
        .map_err(|e| make_error(StatusCode::BAD_REQUEST, &format!("Tokenize failed: {e}")))?
        .get_ids()
        .to_vec();

    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let include_usage = req
        .stream_options
        .as_ref()
        .map_or(false, |so| so.include_usage);

    let engine = state.engine.as_ref().ok_or_else(|| {
        make_error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("Text engine not available ({} model loaded)", state.mode),
        )
    })?;

    // Per-request steering (UCVG groundwork, E1): load and bind the vector
    // here, strictly inside this request's call frame. Nothing global is
    // mutated, so concurrent requests never observe it.
    let control_vector = resolve_control_vector(&state, &req, &headers).await?;

    let response_rx = engine
        .submit(
            request_id.clone(),
            input_ids,
            GenerationParams {
                max_tokens: req.max_completion_tokens.unwrap_or(req.max_tokens),
                temperature: req.temperature.or(Some(0.8)),
                top_p: req.top_p.or(Some(0.95)),
                top_k: req.top_k.or(Some(40)),
                repetition_penalty: req.repetition_penalty.unwrap_or(1.05),
                frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
                presence_penalty: req.presence_penalty.unwrap_or(0.0),
                eos_token_id: state.eos_token_id.clone(),
                stop: req.stop.map_or_else(Vec::new, StringOrArray::into_vec),
                tool_names: tools.map_or_else(Vec::new, |tools| {
                    tools.iter().map(|t| t.function.name.clone()).collect()
                }),
                control_vector,
            },
        )
        .map_err(|e| make_error(StatusCode::SERVICE_UNAVAILABLE, &e.to_string()))?;

    if req.stream {
        let model_name = state.model_name.clone();
        let stream = sse::make_chat_sse_stream(
            request_id,
            model_name,
            response_rx,
            include_usage,
            crate::reasoning::ReasoningSplitter::for_prompt(&formatted),
        );
        Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let (full_text, prompt_tokens, completion_tokens, finish_reason) =
            collect_response(response_rx).await?;

        // The opening `<think>` lives in the prompt, not the output, so the
        // split is decided from `formatted`.
        let (reasoning_content, content) = crate::reasoning::split_complete(&formatted, &full_text);

        // Tool calls are parsed out of what remains after the scratchpad, so a
        // call the model merely *considered* while thinking is not executed.
        let parsed = crate::tools::parse_output(&content);
        // OpenAI signals a tool turn with `finish_reason: "tool_calls"`, which
        // is how clients know to run the tools rather than show the text.
        let finish_reason = if parsed.has_calls() {
            "tool_calls".to_string()
        } else {
            finish_reason
        };

        let response = ChatCompletionResponse {
            id: request_id,
            object: "chat.completion".into(),
            created: now_epoch(),
            model: state.model_name.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage::assistant_with_tools(
                    parsed.content,
                    reasoning_content,
                    parsed.tool_calls,
                ),
                finish_reason: Some(finish_reason),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        };
        Ok(Json(response).into_response())
    }
}

// ─────────────────────────────────────────────────────────────
//  Text Completions
// ─────────────────────────────────────────────────────────────


/// Resolve per-request steering config from the JSON body field and the
/// `x-control-vector` header (same JSON shape; the body field wins).
///
/// Returns `None` when neither is present, an `Arc`-shared
/// [`SteeringApplier`] otherwise. The vector file is loaded per request —
/// deliberately not cached — so hot reload (E3) falls out for free.
#[allow(clippy::type_complexity)]
async fn resolve_control_vector(
    state: &AppState,
    req: &ChatCompletionRequest,
    headers: &axum::http::HeaderMap,
) -> Result<Option<std::sync::Arc<crane_core::steering::SteeringApplier>>, (
    StatusCode,
    Json<ErrorResponse>,
)> {
    let spec = match (&req.control_vector, headers.get("x-control-vector")) {
        (Some(spec), _) => Some(spec.clone()),
        (None, Some(raw)) => {
            let raw = raw.to_str().map_err(|_| {
                make_error(
                    StatusCode::BAD_REQUEST,
                    "x-control-vector header is not valid UTF-8",
                )
            })?;
            Some(serde_json::from_str(raw).map_err(|e| {
                make_error(
                    StatusCode::BAD_REQUEST,
                    &format!("invalid x-control-vector header JSON: {e}"),
                )
            })?)
        },
        (None, None) => None,
    };
    let Some(spec) = spec else {
        return Ok(None);
    };
    // Security: the path arrives from the client, so it must stay inside the
    // operator-configured steering directory. Without a configured directory
    // control vectors are rejected outright — file contents are never read
    // from arbitrary client-supplied locations.
    let Some(root) = state.steering_dir.as_deref() else {
        return Err(make_error(
            StatusCode::BAD_REQUEST,
            "control vectors are disabled: server was not started with --steering-dir",
        ));
    };
    let path = crane_core::steering::SteeringVector::confine_path(root, &spec.path).map_err(
        |e| {
            tracing::warn!(path = %spec.path, error = %e, "control vector rejected");
            make_error(
                StatusCode::BAD_REQUEST,
                &format!("control vector rejected: {e}"),
            )
        },
    )?;
    // The file read is blocking disk I/O; keep it off the async runtime's
    // worker threads. Client-facing errors stay generic — details are logged.
    let applier = tokio::task::spawn_blocking(move || {
        crane_core::steering::SteeringVector::load_json(path).map(|v| {
            let mode = crane_core::steering::SteeringMode::parse(spec.mode.as_deref());
            std::sync::Arc::new(crane_core::steering::SteeringApplier::new(
                std::sync::Arc::new(v),
                mode,
                spec.strength,
            ))
        })
    })
    .await
    .map_err(|e| {
        tracing::error!("control vector load task panicked: {e}");
        make_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "control vector load failed",
        )
    })?
    .map_err(|e| {
        tracing::warn!("control vector load failed: {e}");
        make_error(
            StatusCode::BAD_REQUEST,
            "control vector rejected: unreadable or invalid file",
        )
    })?;
    Ok(Some(applier))
}

/// `POST /v1/completions` — text completion (no chat template).
///
/// # Errors
///
/// Returns an error response if tokenization fails, if no text engine is
/// loaded, or if the engine rejects the request (e.g. its queue is shutting
/// down).
pub async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let prompt = req.prompt.as_string();
    let include_usage = req
        .stream_options
        .as_ref()
        .map_or(false, |so| so.include_usage);

    let input_ids = state
        .tokenizer
        .encode(prompt.as_str(), true)
        .map_err(|e| make_error(StatusCode::BAD_REQUEST, &format!("Tokenize failed: {e}")))?
        .get_ids()
        .to_vec();

    let request_id = format!("cmpl-{}", uuid::Uuid::new_v4());

    let engine = state.engine.as_ref().ok_or_else(|| {
        make_error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("Text engine not available ({} model loaded)", state.mode),
        )
    })?;

    let response_rx = engine
        .submit(
            request_id.clone(),
            input_ids,
            GenerationParams {
                max_tokens: req.max_completion_tokens.unwrap_or(req.max_tokens),
                temperature: req.temperature.or(Some(0.8)),
                top_p: req.top_p.or(Some(0.95)),
                top_k: req.top_k.or(Some(40)),
                repetition_penalty: req.repetition_penalty.unwrap_or(1.05),
                frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
                presence_penalty: req.presence_penalty.unwrap_or(0.0),
                eos_token_id: state.eos_token_id.clone(),
                stop: req.stop.map_or_else(Vec::new, StringOrArray::into_vec),
                // `/v1/completions` is raw text completion with no chat
                // template, tool concept, or steering header.
                tool_names: Vec::new(),
                control_vector: None,
            },
        )
        .map_err(|e| make_error(StatusCode::SERVICE_UNAVAILABLE, &e.to_string()))?;

    if req.stream {
        let model_name = state.model_name.clone();
        let stream =
            sse::make_completion_sse_stream(request_id, model_name, response_rx, include_usage);
        Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let (full_text, prompt_tokens, completion_tokens, finish_reason) =
            collect_response(response_rx).await?;

        let response = CompletionResponse {
            id: request_id,
            object: "text_completion".into(),
            created: now_epoch(),
            model: state.model_name.clone(),
            choices: vec![CompletionChoice {
                index: 0,
                text: full_text,
                finish_reason: Some(finish_reason),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        };
        Ok(Json(response).into_response())
    }
}

// ─────────────────────────────────────────────────────────────
//  Models
// ─────────────────────────────────────────────────────────────

/// `GET /v1/models` — list available models.
pub async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(ModelList {
        object: "list".into(),
        data: vec![make_model_info(&state)],
    })
}

/// `GET /v1/models/:model_id` — retrieve a specific model.
///
/// # Errors
///
/// Returns a 404 error response if `model_id` does not match the loaded
/// model.
pub async fn retrieve_model(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Result<Json<ModelInfo>, (StatusCode, Json<ErrorResponse>)> {
    if model_id == state.model_name {
        Ok(Json(make_model_info(&state)))
    } else {
        Err(make_error(
            StatusCode::NOT_FOUND,
            &format!(
                "Model '{model_id}' not found. Available: {}",
                state.model_name
            ),
        ))
    }
}

fn make_model_info(state: &AppState) -> ModelInfo {
    ModelInfo {
        id: state.model_name.clone(),
        object: "model".into(),
        created: state.server_start_time,
        owned_by: "crane".into(),
        max_model_len: None,
        permission: None,
    }
}

// ─────────────────────────────────────────────────────────────
//  Tokenize / Detokenize
// ─────────────────────────────────────────────────────────────

/// `POST /v1/tokenize` or `POST /tokenize`
///
/// # Errors
///
/// Returns an error response if neither `text` nor `messages` is provided,
/// if the chat template fails to render `messages`, or if tokenization
/// fails.
pub async fn tokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, (StatusCode, Json<ErrorResponse>)> {
    // Determine the text to tokenize.
    let text = if let Some(messages) = &req.messages {
        // Apply chat template first.
        state.chat_template.apply(messages).map_err(|e| {
            make_error(
                StatusCode::BAD_REQUEST,
                &format!("Chat template failed: {e}"),
            )
        })?
    } else if let Some(text) = &req.text {
        text.clone()
    } else {
        return Err(make_error(
            StatusCode::BAD_REQUEST,
            "Either 'text' or 'messages' must be provided",
        ));
    };

    let encoding = state
        .tokenizer
        .encode(text.as_str(), req.add_special_tokens)
        .map_err(|e| make_error(StatusCode::BAD_REQUEST, &format!("Tokenize failed: {e}")))?;

    let tokens = encoding.get_ids().to_vec();
    let count = tokens.len();

    Ok(Json(TokenizeResponse { tokens, count }))
}

/// `POST /v1/detokenize` or `POST /detokenize`
///
/// # Errors
///
/// Returns an error response if decoding `req.tokens` fails.
pub async fn detokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<DetokenizeResponse>, (StatusCode, Json<ErrorResponse>)> {
    let text = state
        .tokenizer
        .decode(&req.tokens, true)
        .map_err(|e| make_error(StatusCode::BAD_REQUEST, &format!("Detokenize failed: {e}")))?;

    Ok(Json(DetokenizeResponse { text }))
}

// ─────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────

/// Collect all response chunks into (`full_text`, `prompt_tokens`, `completion_tokens`, `finish_reason`).
async fn collect_response(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<EngineResponse>,
) -> Result<(String, usize, usize, String), (StatusCode, Json<ErrorResponse>)> {
    let mut full_text = String::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = "length".to_string();

    while let Some(resp) = rx.recv().await {
        match resp {
            EngineResponse::Token { text, .. } => {
                full_text.push_str(&text);
            },
            EngineResponse::Finished {
                full_text: ft,
                prompt_tokens: pt,
                completion_tokens: ct,
                finish_reason: fr,
                ..
            } => {
                full_text = ft;
                prompt_tokens = pt;
                completion_tokens = ct;
                finish_reason = fr;
                break;
            },
            EngineResponse::Error(e) => {
                return Err(make_error(StatusCode::INTERNAL_SERVER_ERROR, &e));
            },
        }
    }

    Ok((full_text, prompt_tokens, completion_tokens, finish_reason))
}
