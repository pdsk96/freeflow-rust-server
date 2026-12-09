# freeflow-rust-server

Rust (axum) API server exposing Anthropic- and OpenAI-compatible endpoints
backed by a catalog of 5 free, 1M+-context models, with API-key management.

## Run

```sh
cargo build --release
RUST_BIND=127.0.0.1:3001 ./target/release/freeflow-rust-server
```

`RUST_BIND` sets the listen address (default `127.0.0.1:3001`; `PORT` is
also honoured). `RUST_ENABLE_CORS=false` disables the permissive CORS layer.
The server shuts down gracefully on SIGINT/SIGTERM.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health`, `/` | Health check (unauthenticated) |
| GET/POST | `/v1/models` | Model catalog (OpenAI list shape) |
| POST | `/v1/chat/completions` | OpenAI chat completions |
| POST | `/v1/messages` | Anthropic messages |
| POST | `/v1/messages/count_tokens` | Anthropic token counting |
| POST | `/v1/responses` | OpenAI Responses API |
| POST | `/v1/api-key/generate` | Generate API key (`{"name": "..."}` optional) |
| GET | `/v1/api-keys` | List API keys with metadata |
| DELETE/POST | `/v1/api-keys/:key/revoke` | Revoke a key (`/v1/api-keys/revoke?key=...` also works) |
| PUT/POST | `/v1/api-keys/:key/rotate` | Rotate a key, optionally renaming via `{"name": "..."}` |

Catalogue models: `nemotron-3.5-lightning-free`,
`nemotron-3.5-super-vl-free`, `deepseek-v4.1-flash-free`,
`mimo-v2.6-flash-free`, `freeflow/nemotron-3.5-lightning-free`.

## API-key validation (optional)

Supplying a key makes it mandatory to be valid; supplying none is allowed.
A key may be passed as `?key=<key>`, `Authorization: Bearer <key>`, or the
`x-api-key` header. Unknown or revoked keys receive
`403 {"error":"invalid_api_key","message":"Valid API key required"}`.
