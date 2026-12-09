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
    upstream_url: String,
    upstream_token: String,
    http: reqwest::Client,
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
    min_context: Option<String>,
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

// Model selection for upstream forwarding lives in apply_upstream_model below.

fn estimate_tokens(body: &Value) -> u64 {
    let s = serde_json::to_string(body).unwrap_or_default();
    ((s.len() as f64 / 4.0).ceil() as u64).max(1)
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

/// Map legacy local catalog ids (OpenCode-sourced, currently quota-exhausted
/// upstream) to working FreeFlowPack upstream ids. Unknown ids pass through.
fn map_model_id(id: &str) -> &str {
    match id {
        "nemotron-3.5-lightning-free" | "freeflow/nemotron-3.5-lightning-free" => {
            "nvidia/nemotron-3.5-lightning:free"
        }
        "nemotron-3.5-super-vl-free" => "nvidia/nemotron-3.5-super-vl:free",
        "deepseek-v4.1-flash-free" | "mimo-v2.6-flash-free" => "kilo-auto/free",
        other => other,
    }
}

fn apply_upstream_model(state: &AppState, body: &mut Value) {
    let requested = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let mapped = if requested.is_empty() {
        state.default_model.clone()
    } else {
        map_model_id(&requested).to_string()
    };
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".to_string(), Value::String(mapped));
    }
}

fn upstream_error_response(status: StatusCode, text: &str) -> Response {
    match serde_json::from_str::<Value>(text) {
        Ok(v) => (status, Json(v)).into_response(),
        Err(_) => (
            status,
            Json(json!({ "error": "upstream_error", "message": text })),
        )
            .into_response(),
    }
}

/// Forward a JSON request to the FreeFlowPack gateway upstream and relay the
/// response (including SSE streams). Streaming responses are collected from
/// upstream first and then re-sent as a complete SSE body, so clients receive
/// every event but not incrementally.
async fn forward_to_upstream(
    state: &AppState,
    path: &str,
    body: &Value,
    headers: &HeaderMap,
) -> Response {
    let url = format!(
        "{}/{}",
        state.upstream_url.trim_end_matches('/'),
        path.trim_start_matches('/')
    );
    let mut req = state.http.post(&url).json(body);
    if !state.upstream_token.is_empty() {
        req = req.bearer_auth(&state.upstream_token);
    }
    for name in ["anthropic-version", "anthropic-beta"] {
        if let Some(v) = headers.get(name) {
            req = req.header(name, v.clone());
        }
    }
    let stream = wants_stream(body);
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": "upstream_unavailable",
                    "message": format!("FreeFlowPack upstream request failed: {}", e)
                })),
            )
                .into_response()
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let text = match resp.text().await {
        Ok(t) => t,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": "upstream_read_error",
                    "message": e.to_string()
                })),
            )
                .into_response()
        }
    };
    if !status.is_success() {
        return upstream_error_response(status, &text);
    }
    if stream || ctype.contains("text/event-stream") {
        return sse_response(text);
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(v) => (status, Json(v)).into_response(),
        Err(_) => Response::builder()
            .status(status)
            .header("content-type", "application/json")
            .body(Body::from(text))
            .unwrap_or_else(|_| Response::new(Body::empty())),
    }
}

#[axum::debug_handler]
async fn health_handler(State(state): State<AppState>) -> Json<Value> {
    let keys_count = state.api_store.lock().map(|s| s.keys.len()).unwrap_or(0);
    let upstream_health = format!("{}/health", state.upstream_url.trim_end_matches('/'));
    let (upstream_connected, upstream_models) = match state
        .http
        .get(&upstream_health)
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let count = resp
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v.get("models").and_then(|m| m.as_u64()));
            (true, count)
        }
        _ => (false, None),
    };
    Json(json!({
        "status": "ok",
        "service": "freeflowpack-rust",
        "version": "0.1.0",
        "models_loaded": upstream_models.map(|n| n as usize).unwrap_or(state.models.len()),
        "models_source": if upstream_models.is_some() { "upstream" } else { "local-fallback" },
        "api_keys_count": keys_count,
        "upstream_url": state.upstream_url,
        "upstream_connected": upstream_connected,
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
    // Prefer the live FreeFlowPack upstream catalog; fall back to the local
    // catalog only when upstream is unreachable.
    let mut models_url = format!(
        "{}/v1/models",
        state.upstream_url.trim_end_matches('/')
    );
    if let Some(mc) = &query.min_context {
        let digits: String = mc.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            models_url = format!("{}?min_context={}", models_url, digits);
        }
    }
    let mut models_req = state.http.get(&models_url);
    if !state.upstream_token.is_empty() {
        models_req = models_req.bearer_auth(&state.upstream_token);
    }
    if let Ok(resp) = models_req.send().await {
        if resp.status().is_success() {
            if let Ok(mut v) = resp.json::<Value>().await {
                if let Some(data) = v.get_mut("data").and_then(|d| d.as_array_mut()) {
                    for item in data.iter_mut() {
                        if let Some(obj) = item.as_object_mut() {
                            if !obj.contains_key("type") {
                                obj.insert("type".to_string(), Value::String("model".to_string()));
                            }
                            if !obj.contains_key("created_at") {
                                obj.insert(
                                    "created_at".to_string(),
                                    Value::String("1970-01-01T00:00:00Z".to_string()),
                                );
                            }
                        }
                    }
                }
                if let Some(obj) = v.as_object_mut() {
                    obj.entry("object".to_string())
                        .or_insert_with(|| Value::String("list".to_string()));
                    obj.entry("has_more".to_string())
                        .or_insert_with(|| Value::Bool(false));
                }
                return (StatusCode::OK, Json(v));
            }
        }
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
    let mut body = body;
    apply_upstream_model(&state, &mut body);
    forward_to_upstream(&state, "/v1/chat/completions", &body, &headers).await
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
    let mut body = body;
    apply_upstream_model(&state, &mut body);
    forward_to_upstream(&state, "/v1/messages", &body, &headers).await
}

#[axum::debug_handler]
async fn count_tokens_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !is_authorized(&state, &query, &headers) {
        return forbidden().into_response();
    }
    // Prefer upstream token counting; fall back to the local estimate when
    // upstream is unreachable or returns an error.
    let mut upstream_body = body.clone();
    apply_upstream_model(&state, &mut upstream_body);
    let resp =
        forward_to_upstream(&state, "/v1/messages/count_tokens", &upstream_body, &headers).await;
    if resp.status().is_success() {
        return resp;
    }
    let input_tokens = estimate_tokens(&body);
    (
        StatusCode::OK,
        Json(json!({ "input_tokens": input_tokens })),
    )
        .into_response()
}

#[axum::debug_handler]
async fn openai_responses_handler(
    State(state): State<AppState>,
    Query(query): Query<QueryParams>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !is_authorized(&state, &query, &headers) {
        return forbidden().into_response();
    }
    let mut body = body;
    apply_upstream_model(&state, &mut body);
    forward_to_upstream(&state, "/v1/responses", &body, &headers).await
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
    // Fallback catalog, used only when the live FreeFlowPack upstream
    // catalog cannot be reached. Entries are real upstream model ids.
    let models = vec![
        RegisteredModel { id: "kilo-auto/free".into(), name: "Kilo Auto (Free Router)".into(), source: "kilo".into(), context_window: 256_000, max_tokens: None, reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "nvidia/nemotron-3.5-lightning:free".into(), name: "NVIDIA Nemotron 3.5 Lightning [Kilo]".into(), source: "kilo".into(), context_window: 1_000_000, max_tokens: Some(235_929), reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "nvidia/nemotron-3.5-super-vl:free".into(), name: "NVIDIA Nemotron 3.5 Super VL [Kilo]".into(), source: "kilo".into(), context_window: 1_048_576, max_tokens: Some(235_929), reasoning: true, input: vec!["text".into(), "image".into()], api: "openai-chat".into() },
        RegisteredModel { id: "ovh-free/gpt-oss-20b".into(), name: "GPT-OSS 20B [OVH]".into(), source: "ovh".into(), context_window: 131_072, max_tokens: None, reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
        RegisteredModel { id: "ovh-free/Qwen3.5-9B".into(), name: "Qwen3.5 9B [OVH]".into(), source: "ovh".into(), context_window: 262_144, max_tokens: None, reasoning: true, input: vec!["text".into()], api: "openai-chat".into() },
    ];
    let default_model = models
        .first()
        .map(|m| m.id.clone())
        .unwrap_or_else(|| "kilo-auto/free".to_string());
    let upstream_url = std::env::var("FREEFLOW_UPSTREAM_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:28181".to_string());
    let upstream_token =
        std::env::var("FREEFLOW_UPSTREAM_TOKEN").unwrap_or_else(|_| "freeflow".to_string());
    let upstream_timeout = std::env::var("FREEFLOW_UPSTREAM_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(300);
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(upstream_timeout))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("Failed to build HTTP client");
    let state = AppState {
        models,
        default_model,
        api_store: Arc::new(Mutex::new(ApiKeyStore::default())),
        upstream_url,
        upstream_token,
        http,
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
