use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use tokio::net::TcpListener;
use tower_http::cors::CorsLayer;

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
struct ApiKeyRecord {
    name: String,
    created_at: u64,
    usage_count: u64,
    last_used: Option<u64>,
}

#[derive(Default)]
struct ApiKeyStore {
    keys: HashMap<String, ApiKeyRecord>,
    next_id: u64,
}

fn sanitize(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "key".to_string()
    } else {
        trimmed.to_string()
    }
}

impl ApiKeyStore {
    fn validate_and_touch(&mut self, key: &str) -> bool {
        match self.keys.get_mut(key) {
            Some(rec) => {
                rec.usage_count += 1;
                rec.last_used = Some(now_secs());
                true
            }
            None => false,
        }
    }

    fn generate(&mut self, name: String) -> String {
        let safe = sanitize(&name);
        loop {
            self.next_id += 1;
            let key = format!("ff-{}-{}", safe, self.next_id);
            if !self.keys.contains_key(&key) {
                self.keys.insert(
                    key.clone(),
                    ApiKeyRecord {
                        name: name.clone(),
                        created_at: now_secs(),
                        usage_count: 0,
                        last_used: None,
                    },
                );
                return key;
            }
        }
    }

    fn revoke(&mut self, key: &str) -> bool {
        self.keys.remove(key).is_some()
    }
}

#[derive(Clone)]
struct AppState {
    models: Vec<RegisteredModel>,
    default_model: String,
    api_store: Arc<Mutex<ApiKeyStore>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RegisteredModel {
    id: String,
    name: String,
    source: String,
    context_window: usize,
    max_tokens: Option<usize>,
    reasoning: bool,
    input: Vec<String>,
    api: String,
}

#[derive(Debug, Default, Deserialize)]
struct QueryParams {
    key: Option<String>,
}

fn key_from_request(query: &QueryParams, headers: &HeaderMap) -> Option<String> {
    if let Some(k) = &query.key {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    if let Some(v) = headers.get("authorization") {
        if let Ok(s) = v.to_str() {
            let s = s.trim();
            let token = if s.len() >= 7 && s[..7].eq_ignore_ascii_case("bearer ") {
                s[7..].trim()
            } else {
                s
            };
            if !token.is_empty() {
                return Some(token.to_string());
            }
        }
    }
    for name in ["x-api-key", "x_api_key"] {
        if let Some(v) = headers.get(name) {
            if let Ok(s) = v.to_str() {
                if !s.trim().is_empty() {
                    return Some(s.trim().to_string());
                }
            }
        }
    }
    None
}

/// Optional API-key validation: no key supplied -> allowed.
/// A key supplied via `?key=...`, `Authorization: Bearer ...` or
/// `x-api-key` must exist in the store, otherwise access is denied.
fn is_authorized(state: &AppState, query: &QueryParams, headers: &HeaderMap) -> bool {
    match key_from_request(query, headers) {
        None => true,
        Some(k) => state
            .api_store
            .lock()
            .map(|mut store| store.validate_and_touch(&k))
            .unwrap_or(false),
    }
}

fn forbidden() -> (StatusCode, Json<Value>) {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": "invalid_api_key",
            "message": "Valid API key required"
        })),
    )
}

fn model_for(state: &AppState, requested: Option<&str>) -> RegisteredModel {
    if let Some(id) = requested {
        if let Some(m) = state.models.iter().find(|m| m.id == id) {
            return m.clone();
        }
    }
    state
        .models
        .iter()
        .find(|m| m.id == state.default_model)
        .or_else(|| state.models.first())
        .expect("at least one model configured")
        .clone()
}

fn estimate_tokens(body: &Value) -> u64 {
    let s = serde_json::to_string(body).unwrap_or_default();
    ((s.len() as f64 / 4.0).ceil() as u64).max(1)
}

fn requested_model(body: &Value) -> Option<&str> {
    body.get("model").and_then(|v| v.as_str())
}

fn wants_stream(body: &Value) -> bool {
    body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false)
}

fn sse_response(text: String) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from(text))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn anthropic_stream_body(model_id: &str, prompt: u64, completion: u64) -> String {
    let msg_id = format!("msg_{}", now_secs());
    let text = "freeflowpack-rust simulated response";
    let events: Vec<(&str, Value)> = vec![
        (
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": prompt, "output_tokens": 0 }
                }
            }),
        ),
        (
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
        ),
        ("ping", json!({ "type": "ping" })),
        (
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": text }
            }),
        ),
        (
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": 0 }),
        ),
        (
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "end_turn", "stop_sequence": Value::Null },
                "usage": { "output_tokens": completion }
            }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ];
    events
        .iter()
        .map(|(name, data)| {
            format!(
                "event: {}\ndata: {}\n\n",
                name,
                serde_json::to_string(data).unwrap_or_default()
            )
        })
        .collect()
}

fn openai_stream_body(model_id: &str, prompt: u64, completion: u64) -> String {
    let id = format!("chatcmpl-{}", now_secs());
    let created = now_secs();
    let first = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": "freeflowpack-rust simulated response" },
            "finish_reason": Value::Null
        }]
    });
    let last = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion
        }
    });
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        serde_json::to_string(&first).unwrap_or_default(),
        serde_json::to_string(&last).unwrap_or_default()
    )
}

#[axum::debug_handler]
async fn health_handler(State(state): State<AppState>) -> Json<Value> {
    let keys_count = state.api_store.lock().map(|s| s.keys.len()).unwrap_or(0);
    Json(json!({
        "status": "ok",
        "service": "freeflowpack-rust",
        "version": "0.1.0",
        "models_loaded": state.models.len(),
        "api_keys_count": keys_count,
        "timestamp": now_secs()
    }))
}

#[axum::debug_handler]
async fn models_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !is_authorized(&state, &query, &headers) {
        return forbidden();
    }
    let catalog: Vec<Value> = state
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "type": "model",
                "object": "model",
                "created": 0,
                "created_at": "1970-01-01T00:00:00Z",
                "owned_by": m.source,
                "display_name": m.name,
                "context_window": m.context_window,
                "max_output_tokens": m.max_tokens,
                "supports_reasoning": m.reasoning
            })
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": catalog,
            "has_more": false,
            "first_id": state.models.first().map(|m| m.id.clone()),
            "last_id": state.models.last().map(|m| m.id.clone())
        })),
    )
}

#[axum::debug_handler]
async fn openai_chat_completions_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !is_authorized(&state, &query, &headers) {
        return forbidden().into_response();
    }
    let model = model_for(&state, requested_model(&body));
    let prompt = estimate_tokens(&body);
    let completion = 20u64;
    if wants_stream(&body) {
        return sse_response(openai_stream_body(&model.id, prompt, completion));
    }
    (
        StatusCode::OK,
        Json(json!({
            "id": format!("chatcmpl-{}", now_secs()),
            "object": "chat.completion",
            "created": now_secs(),
            "model": model.id,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "freeflowpack-rust simulated response"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion
            }
        })),
    )
        .into_response()
}

#[axum::debug_handler]
async fn anthropic_messages_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !is_authorized(&state, &query, &headers) {
        return forbidden().into_response();
    }
    let model = model_for(&state, requested_model(&body));
    let prompt = estimate_tokens(&body);
    let completion = ((prompt / 2) + 10).max(10);
    if wants_stream(&body) {
        return sse_response(anthropic_stream_body(&model.id, prompt, completion));
    }
    (
        StatusCode::OK,
        Json(json!({
            "id": format!("msg_{}", now_secs()),
            "type": "message",
            "role": "assistant",
            "model": model.id,
            "content": [{
                "type": "text",
                "text": "freeflowpack-rust simulated response"
            }],
            "stop_reason": "end_turn",
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": prompt,
                "output_tokens": completion
            }
        })),
    )
        .into_response()
}

#[axum::debug_handler]
async fn count_tokens_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    if !is_authorized(&state, &query, &headers) {
        return forbidden();
    }
    // Validate the requested model exists; unknown models fall back to the default.
    let _ = model_for(&state, requested_model(&body));
    let input_tokens = estimate_tokens(&body);
    (StatusCode::OK, Json(json!({ "input_tokens": input_tokens })))
}

#[axum::debug_handler]
async fn openai_responses_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    if !is_authorized(&state, &query, &headers) {
        return forbidden();
    }
    let model = model_for(&state, requested_model(&body));
    let prompt = estimate_tokens(&body);
    let completion = 15u64;
    (
        StatusCode::OK,
        Json(json!({
            "id": format!("resp_{}", now_secs()),
            "object": "response",
            "created_at": now_secs(),
            "model": model.id,
            "status": "completed",
            "output": [{
                "type": "message",
                "id": format!("msg_{}", now_secs()),
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "freeflowpack-rust simulated response"
                }]
            }],
            "output_text": "freeflowpack-rust simulated response",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "freeflowpack-rust simulated response"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "input_tokens": prompt,
                "output_tokens": completion,
                "total_tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion
            }
        })),
    )
}

fn name_from_body(body: &Option<Json<Value>>) -> String {
    body.as_ref()
        .and_then(|Json(v)| v.get("name").and_then(|n| n.as_str()))
        .map(|s| s.to_string())
        .unwrap_or_else(|| "generated".to_string())
}

#[axum::debug_handler]
async fn generate_api_key_handler(
    State(state): State<AppState>,
    body: Option<Json<Value>>,
) -> Json<Value> {
    let name = name_from_body(&body);
    let mut store = state.api_store.lock().unwrap();
    let key = store.generate(name.clone());
    Json(json!({
        "key": key,
        "name": name,
        "created_at": now_secs()
    }))
}

#[axum::debug_handler]
async fn list_api_keys_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !is_authorized(&state, &query, &headers) {
        return forbidden();
    }
    let store = state.api_store.lock().unwrap();
    let keys: Vec<Value> = store
        .keys
        .iter()
        .map(|(k, rec)| {
            json!({
                "key": k,
                "name": rec.name,
                "created_at": rec.created_at,
                "usage_count": rec.usage_count,
                "last_used": rec.last_used
            })
        })
        .collect();
    let count = keys.len();
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": keys,
            "count": count
        })),
    )
}

fn revoke_one(state: &AppState, key: &str) -> Json<Value> {
    let success = state
        .api_store
        .lock()
        .map(|mut store| store.revoke(key))
        .unwrap_or(false);
    Json(json!({
        "success": success,
        "key": key,
        "message": if success { "API key revoked" } else { "API key not found" }
    }))
}

#[axum::debug_handler]
async fn revoke_api_key_handler(
    State(state): State<AppState>,
    Path(key): Path<String>,
) -> Json<Value> {
    revoke_one(&state, &key)
}

#[axum::debug_handler]
async fn revoke_api_key_query_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
) -> Json<Value> {
    revoke_one(&state, query.key.as_deref().unwrap_or(""))
}

fn rotate_one(state: &AppState, old_key: &str, body: &Option<Json<Value>>) -> (StatusCode, Json<Value>) {
    let mut store = match state.api_store.lock() {
        Ok(s) => s,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "internal_error", "message": "API key store unavailable", "success": false })),
            )
        }
    };
    let old_record = store.keys.remove(old_key);
    let old_record = match old_record {
        Some(rec) => rec,
        None => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({
                    "error": "api_key_not_found",
                    "message": "API key not found",
                    "success": false,
                    "key": old_key
                })),
            )
        }
    };
    let requested = body
        .as_ref()
        .and_then(|Json(v)| v.get("name").and_then(|n| n.as_str()))
        .map(|s| s.to_string());
    let name = requested.unwrap_or(old_record.name.clone());
    let new_key = store.generate(name.clone());
    (
        StatusCode::OK,
        Json(json!({
            "key": new_key,
            "name": name,
            "rotated_from": old_key,
            "created_at": now_secs(),
            "success": true
        })),
    )
}

#[axum::debug_handler]
async fn rotate_api_key_handler(
    State(state): State<AppState>,
    Path(old_key): Path<String>,
    body: Option<Json<Value>>,
) -> (StatusCode, Json<Value>) {
    rotate_one(&state, &old_key, &body)
}

#[axum::debug_handler]
async fn rotate_api_key_query_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    body: Option<Json<Value>>,
) -> (StatusCode, Json<Value>) {
    rotate_one(&state, query.key.as_deref().unwrap_or(""), &body)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let bind_addr = std::env::var("RUST_BIND")
        .ok()
        .or_else(|| std::env::var("PORT").ok().map(|p| format!("127.0.0.1:{}", p)))
        .unwrap_or_else(|| "127.0.0.1:3001".to_string());
    let models = vec![
        RegisteredModel { id: "nemotron-3.5-lightning-free".into(), name: "NVIDIA Nemotron 3.5 Lightning Free".into(), source: "nvidia".into(), context_window: 1_000_000, max_tokens: Some(235_929), reasoning: false, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "nemotron-3.5-super-vl-free".into(), name: "NVIDIA Nemotron 3.5 Super VL Free".into(), source: "nvidia".into(), context_window: 1_048_576, max_tokens: Some(235_929), reasoning: false, input: vec!["text".into(), "image".into()], api: "openai-chat".into() },
        RegisteredModel { id: "deepseek-v4.1-flash-free".into(), name: "DeepSeek V4.1 Flash Free".into(), source: "deepseek".into(), context_window: 1_048_576, max_tokens: Some(393_216), reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "mimo-v2.6-flash-free".into(), name: "Xiaomi MiMo V2.6 Flash Free".into(), source: "xiaomi".into(), context_window: 1_048_576, max_tokens: Some(131_072), reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "freeflow/nemotron-3.5-lightning-free".into(), name: "NVIDIA Nemotron 3.5 Lightning Free".into(), source: "opencode".into(), context_window: 1_000_000, max_tokens: Some(235_929), reasoning: false, input: vec!["text".into()], api: "openai-chat".into() },
    ];
    let default_model = models
        .first()
        .map(|m| m.id.clone())
        .unwrap_or_else(|| "nemotron-3.5-lightning-free".to_string());
    let state = AppState {
        models,
        default_model,
        api_store: Arc::new(Mutex::new(ApiKeyStore::default())),
    };
    let cors_enabled = !matches!(
        std::env::var("RUST_ENABLE_CORS").as_deref(),
        Ok("false") | Ok("0") | Ok("no")
    );
    let listener = TcpListener::bind(&bind_addr).await.expect("Failed to bind");
    tracing::info!("FreeFlowPack-rust server on {:?}", listener.local_addr());
    let graceful_shutdown = async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            match signal(SignalKind::terminate()) {
                Ok(mut term) => {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = term.recv() => {}
                    }
                }
                Err(_) => {
                    let _ = tokio::signal::ctrl_c().await;
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        tracing::info!("Shutdown signal received...");
    };
    let mut router = Router::new()
        .route("/", get(health_handler))
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler).post(models_handler))
        .route("/v1/chat/completions", post(openai_chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .route("/v1/responses", post(openai_responses_handler))
        .route("/v1/api-key/generate", post(generate_api_key_handler))
        .route("/v1/api-keys/generate", post(generate_api_key_handler))
        .route("/v1/api-keys", get(list_api_keys_handler))
        .route("/v1/api-keys/:key/revoke", delete(revoke_api_key_handler).post(revoke_api_key_handler))
        .route("/v1/api-keys/revoke", delete(revoke_api_key_query_handler).post(revoke_api_key_query_handler))
        .route("/v1/api-keys/:key/rotate", put(rotate_api_key_handler).post(rotate_api_key_handler))
        .route("/v1/api-keys/rotate", put(rotate_api_key_query_handler).post(rotate_api_key_query_handler))
        .with_state(state);
    if cors_enabled {
        router = router.layer(CorsLayer::permissive());
    }
    axum::serve(listener, router)
        .with_graceful_shutdown(graceful_shutdown)
        .await
        .expect("Server error");
}
