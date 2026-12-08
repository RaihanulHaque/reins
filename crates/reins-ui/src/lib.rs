//! Embedded local-first Web UI server for Reins (bound strictly to 127.0.0.1).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use reins_core::{CurationStatus, SessionCuration};
use reins_exporters::{ExportFormat, ExportOptions, export_sessions_with_options};
use reins_store::{SessionFilter, TraceStore};

const INDEX_HTML: &str = include_str!("../ui/index.html");

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UiSyncResult {
    pub sources_checked: usize,
    pub sessions_updated: usize,
    pub new_events: usize,
    pub secrets_redacted: usize,
}

#[derive(Debug, Deserialize)]
struct ExportPayload {
    format: String,
    output_path: String,
    harness: Option<String>,
    provider: Option<String>,
    min_quality: Option<f32>,
    #[serde(default)]
    include_proprietary: bool,
    #[serde(default)]
    approved_only: bool,
    max_tool_output_chars: Option<usize>,
    max_est_tokens: Option<u64>,
    val_ratio: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct CuratePayload {
    status: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    notes: String,
}

pub type SyncCallback = Arc<dyn Fn() -> Result<UiSyncResult> + Send + Sync>;

pub struct UiServerHandle {
    pub addr: String,
    shutdown: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl UiServerHandle {
    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Start the embedded Reins Web UI in a background thread.
pub fn spawn_ui_server(
    db_path: PathBuf,
    port: u16,
    on_sync: SyncCallback,
) -> Result<UiServerHandle> {
    let bind = format!("127.0.0.1:{}", port);
    let server = Server::http(&bind)
        .map_err(|e| anyhow::anyhow!("failed to bind Web UI on {}: {}", bind, e))?;
    let actual_addr = server
        .server_addr()
        .to_ip()
        .map(|a| a.to_string())
        .unwrap_or(bind);

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown);

    let join = std::thread::spawn(move || {
        serve_loop(server, db_path, on_sync, shutdown_flag);
    });

    Ok(UiServerHandle {
        addr: actual_addr,
        shutdown,
        join: Some(join),
    })
}

/// Run the embedded Reins Web UI on the current thread until interrupted.
pub fn serve_ui_blocking(db_path: PathBuf, port: u16, on_sync: SyncCallback) -> Result<()> {
    let bind = format!("127.0.0.1:{}", port);
    let server = Server::http(&bind)
        .map_err(|e| anyhow::anyhow!("failed to bind Web UI on {}: {}", bind, e))?;
    let actual_addr = server
        .server_addr()
        .to_ip()
        .map(|a| a.to_string())
        .unwrap_or(bind);
    println!("Reins Web UI running at http://{}", actual_addr);
    println!("Database: {}", db_path.display());
    println!("Local-only (127.0.0.1). Press Ctrl+C to stop.");

    let shutdown = Arc::new(AtomicBool::new(false));
    serve_loop(server, db_path, on_sync, shutdown);
    Ok(())
}

fn serve_loop(
    server: Server,
    db_path: PathBuf,
    on_sync: SyncCallback,
    shutdown: Arc<AtomicBool>,
) {
    while !shutdown.load(Ordering::SeqCst) {
        match server.recv_timeout(Duration::from_millis(150)) {
            Ok(Some(req)) => {
                if let Err(e) = handle_request(req, &db_path, &on_sync) {
                    tracing::warn!(error = %e, "request handling error");
                }
            }
            Ok(None) => continue,
            Err(e) => {
                tracing::error!(error = %e, "http server recv error");
                break;
            }
        }
    }
}

fn handle_request(mut req: Request, db_path: &PathBuf, on_sync: &SyncCallback) -> Result<()> {
    let full_url = req.url().to_string();
    let (path, query_str) = match full_url.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (full_url.as_str(), None),
    };
    let query = parse_query(query_str);
    let method = req.method().clone();

    match (method, path) {
        (Method::Get, "/") | (Method::Get, "/index.html") => {
            respond_html(req, INDEX_HTML)?;
        }
        (Method::Get, "/api/stats") => {
            let store = TraceStore::open(db_path)?;
            let stats = store.compute_stats()?;
            let preflight = store.compute_preflight()?;
            let body = json!({
                "db_path": db_path.display().to_string(),
                "stats": stats,
                "preflight": preflight,
            });
            respond_json(req, StatusCode(200), &body)?;
        }
        (Method::Get, "/api/preflight") => {
            let store = TraceStore::open(db_path)?;
            let preflight = store.compute_preflight()?;
            respond_json(req, StatusCode(200), &preflight)?;
        }
        (Method::Get, "/api/sessions") => {
            let store = TraceStore::open(db_path)?;
            let harness = query.get("harness").filter(|s| !s.is_empty()).cloned();
            let provider = query.get("provider").filter(|s| !s.is_empty()).cloned();
            let policy = query.get("policy").filter(|s| !s.is_empty()).cloned();
            let curation_status = query.get("curation").filter(|s| !s.is_empty()).cloned();
            let search = query
                .get("q")
                .map(|s| s.to_lowercase())
                .filter(|s| !s.is_empty());
            let min_quality = query
                .get("min_quality")
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| *v > 0.0);
            let limit = query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200);

            let filter = SessionFilter {
                harness,
                provider,
                allow_proprietary: policy.as_deref() != Some("open_training"),
                min_quality,
                curation_status,
                limit: Some(limit),
            };
            let mut items = store.load_session_summaries(&filter)?;
            if policy.as_deref() == Some("task_and_eval_only") {
                items.retain(|it| it.session.training_policy.as_str() == "task_and_eval_only");
            }
            if let Some(q) = search {
                items.retain(|it| {
                    let s = &it.session;
                    let tags_match = it
                        .curation
                        .as_ref()
                        .map(|c| c.tags.iter().any(|t| t.to_lowercase().contains(&q)))
                        .unwrap_or(false);
                    tags_match
                        || s.session_id.to_lowercase().contains(&q)
                        || s.native_session_id.to_lowercase().contains(&q)
                        || s.harness.as_str().to_lowercase().contains(&q)
                        || s.provider.as_str().to_lowercase().contains(&q)
                        || s.model
                            .as_deref()
                            .unwrap_or("")
                            .to_lowercase()
                            .contains(&q)
                        || s.title
                            .as_deref()
                            .unwrap_or("")
                            .to_lowercase()
                            .contains(&q)
                        || s.workspace_path
                            .as_deref()
                            .unwrap_or("")
                            .to_lowercase()
                            .contains(&q)
                        || s.git_branch
                            .as_deref()
                            .unwrap_or("")
                            .to_lowercase()
                            .contains(&q)
                });
            }
            respond_json(req, StatusCode(200), &json!({ "sessions": items }))?;
        }
        (Method::Post, p) if p.starts_with("/api/sessions/") && p.ends_with("/curate") => {
            let id = p
                .trim_start_matches("/api/sessions/")
                .trim_end_matches("/curate");
            let mut body_str = String::new();
            req.as_reader()
                .read_to_string(&mut body_str)
                .context("reading curate payload")?;
            let payload: CuratePayload = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    respond_json(
                        req,
                        StatusCode(400),
                        &json!({ "error": format!("invalid json: {}", e) }),
                    )?;
                    return Ok(());
                }
            };
            let store = TraceStore::open(db_path)?;
            let cur = SessionCuration {
                session_id: id.to_string(),
                status: CurationStatus::from_str_lossy(&payload.status),
                tags: payload.tags,
                notes: payload.notes,
                updated_at: None,
            };
            store.save_curation(&cur)?;
            respond_json(req, StatusCode(200), &cur)?;
        }
        (Method::Get, p) if p.starts_with("/api/sessions/") => {
            let id = p.trim_start_matches("/api/sessions/");
            let store = TraceStore::open(db_path)?;
            match store.load_single_session(id)? {
                Some(full) => respond_json(req, StatusCode(200), &full)?,
                None => respond_json(
                    req,
                    StatusCode(404),
                    &json!({ "error": "session not found" }),
                )?,
            }
        }
        (Method::Post, "/api/sync") => match on_sync() {
            Ok(res) => respond_json(req, StatusCode(200), &res)?,
            Err(e) => respond_json(
                req,
                StatusCode(500),
                &json!({ "error": format!("sync failed: {}", e) }),
            )?,
        },
        (Method::Post, "/api/export") => {
            let mut body_str = String::new();
            req.as_reader()
                .read_to_string(&mut body_str)
                .context("reading export request body")?;
            let payload: ExportPayload = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    respond_json(
                        req,
                        StatusCode(400),
                        &json!({ "error": format!("invalid json: {}", e) }),
                    )?;
                    return Ok(());
                }
            };
            let fmt = match payload.format.as_str() {
                "universal" => ExportFormat::Universal,
                "sft" => ExportFormat::Sft,
                "dpo" => ExportFormat::Dpo,
                "harbor" => ExportFormat::HarborGrpo,
                other => {
                    respond_json(
                        req,
                        StatusCode(400),
                        &json!({ "error": format!("unknown format: {}", other) }),
                    )?;
                    return Ok(());
                }
            };
            let allow_prop = payload.include_proprietary
                || matches!(fmt, ExportFormat::HarborGrpo | ExportFormat::Universal);
            let store = TraceStore::open(db_path)?;
            let sessions = store.load_full_sessions(&SessionFilter {
                harness: payload.harness.filter(|s| !s.is_empty()),
                provider: payload.provider.filter(|s| !s.is_empty()),
                allow_proprietary: allow_prop,
                min_quality: payload.min_quality.filter(|v| *v > 0.0),
                curation_status: if payload.approved_only {
                    Some("approved".into())
                } else {
                    None
                },
                limit: None,
            })?;
            let opts = ExportOptions {
                max_tool_output_chars: payload.max_tool_output_chars.or(Some(8_000)),
                max_est_tokens: payload.max_est_tokens,
                val_ratio: payload.val_ratio.filter(|r| *r > 0.0),
            };
            let out_path = PathBuf::from(&payload.output_path);
            let summary = export_sessions_with_options(&sessions, fmt, &out_path, &opts)?;
            respond_json(req, StatusCode(200), &summary)?;
        }
        _ => {
            respond_json(req, StatusCode(404), &json!({ "error": "not found" }))?;
        }
    }

    Ok(())
}

fn respond_html(req: Request, body: &str) -> Result<()> {
    let header = Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..])
        .map_err(|_| anyhow::anyhow!("invalid header"))?;
    let resp = Response::from_string(body).with_header(header);
    req.respond(resp)?;
    Ok(())
}

fn respond_json<T: Serialize>(req: Request, status: StatusCode, val: &T) -> Result<()> {
    let body = serde_json::to_string(val)?;
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
        .map_err(|_| anyhow::anyhow!("invalid header"))?;
    let resp = Response::from_string(body)
        .with_status_code(status)
        .with_header(header);
    req.respond(resp)?;
    Ok(())
}

fn parse_query(q: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(qs) = q else {
        return map;
    };
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(url_decode(k), url_decode(v));
        }
    }
    map
}

fn url_decode(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                    if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                        out.push(val);
                        i += 3;
                        continue;
                    }
                }
                out.push(bytes[i]);
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
