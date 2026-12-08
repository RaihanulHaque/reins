//! Reins CLI: Universal local coding-agent trajectory extractor & harness-adapter dataset builder.

use anyhow::{Context, Result};
use chrono::Utc;
use clap::{Parser, Subcommand, ValueEnum};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use reins_connectors::default_connectors;
use reins_core::{Connector, SourceCursor};
use reins_exporters::{ExportFormat, ExportOptions, export_sessions_with_options};
use reins_sanitize::{Redactor, score_session};
use reins_store::{SessionFilter, TraceStore};
use reins_ui::{UiSyncResult, serve_ui_blocking, spawn_ui_server};

#[derive(Parser)]
#[command(
    name = "reins",
    version,
    about = "Universal local coding-agent trajectory extractor & harness-adapter dataset builder"
)]
struct Cli {
    /// Path to local Reins SQLite store (defaults to ~/.local/share/reins/traces.db)
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Backfill all historical logs and catch up any incremental changes across all harnesses.
    Sync,

    /// Run an initial backfill, then watch all harness directories in real time day-to-day.
    Watch {
        /// Debounce window in milliseconds before syncing changed files.
        #[arg(long, default_value_t = 1200)]
        debounce_ms: u64,

        /// Also serve the embedded Web UI alongside the real-time watcher.
        #[arg(long, default_value_t = false)]
        ui: bool,

        /// Port for the embedded Web UI when `--ui` is enabled.
        #[arg(long, default_value_t = 7842)]
        port: u16,
    },

    /// Launch the embedded local-only Web UI dashboard (http://127.0.0.1:7842).
    Ui {
        /// Port to bind on 127.0.0.1.
        #[arg(short, long, default_value_t = 7842)]
        port: u16,

        /// Skip the automatic initial sync pass on startup.
        #[arg(long, default_value_t = false)]
        no_initial_sync: bool,
    },

    /// Print summary statistics grouped by harness, provider, training policy, and model.
    Stats,

    /// Export trajectories from the universal store into SFT, DPO, Harbor GRPO, or Universal JSONL.
    Export {
        #[arg(long, value_enum)]
        format: CliExportFormat,

        /// Output file path (or directory for `--format harbor`).
        #[arg(short, long)]
        output: PathBuf,

        /// Filter by harness (claude_code, antigravity, opencode).
        #[arg(long)]
        harness: Option<String>,

        /// Filter by provider (anthropic, google, deepseek, open_weight, ...).
        #[arg(long)]
        provider: Option<String>,

        /// Minimum heuristic quality score (0.0 to 1.0).
        #[arg(long)]
        min_quality: Option<f32>,

        /// Include proprietary-provider sessions for completion exports (SFT/DPO).
        /// Note: Harbor GRPO & Universal exports automatically allow all sessions because
        /// Harbor exports only your prompts + test verifiers (no proprietary model completions).
        #[arg(long, default_value_t = false)]
        include_proprietary: bool,

        /// Export only sessions marked 'approved' via the Web UI.
        #[arg(long, default_value_t = false)]
        approved_only: bool,

        /// Head+tail truncate tool outputs longer than N characters (0 = unlimited).
        #[arg(long, default_value_t = 8000)]
        max_tool_output_chars: usize,

        /// Skip sessions whose estimated token footprint exceeds this budget.
        #[arg(long)]
        max_tokens: Option<u64>,

        /// Leak-free workspace-grouped validation split ratio (e.g. 0.15 for 85/15 train/val).
        #[arg(long)]
        val_ratio: Option<f32>,

        /// Limit number of sessions exported.
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Print (or write) a Linux `systemd --user` service file to run `reins watch` in the background.
    InstallService {
        /// Write directly to ~/.config/systemd/user/reins.service
        #[arg(long, default_value_t = false)]
        write: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliExportFormat {
    Universal,
    Sft,
    Dpo,
    Harbor,
}

impl From<CliExportFormat> for ExportFormat {
    fn from(v: CliExportFormat) -> Self {
        match v {
            CliExportFormat::Universal => ExportFormat::Universal,
            CliExportFormat::Sft => ExportFormat::Sft,
            CliExportFormat::Dpo => ExportFormat::Dpo,
            CliExportFormat::Harbor => ExportFormat::HarborGrpo,
        }
    }
}

fn default_db_path() -> PathBuf {
    dirs::data_local_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("reins")
        .join("traces.db")
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "reins=info".into()),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let db_path = cli.db.unwrap_or_else(default_db_path);

    match cli.command {
        Commands::Sync => {
            let mut store = TraceStore::open(&db_path)?;
            let connectors = default_connectors();
            let redactor = Redactor::default();
            let report = run_sync_pass(&mut store, &connectors, &redactor)?;
            println!(
                "Sync complete -> {} sources checked | {} sessions updated | {} new events | {} secrets redacted\nStore: {}",
                report.sources_checked,
                report.sessions_updated,
                report.new_events,
                report.secrets_redacted,
                db_path.display()
            );
        }
        Commands::Watch {
            debounce_ms,
            ui,
            port,
        } => {
            run_watch(&db_path, Duration::from_millis(debounce_ms), ui, port)?;
        }
        Commands::Ui {
            port,
            no_initial_sync,
        } => {
            if !no_initial_sync {
                let mut store = TraceStore::open(&db_path)?;
                let connectors = default_connectors();
                let redactor = Redactor::default();
                let report = run_sync_pass(&mut store, &connectors, &redactor)?;
                println!(
                    "[startup sync] {} sources | {} sessions | {} new events | {} secrets redacted",
                    report.sources_checked,
                    report.sessions_updated,
                    report.new_events,
                    report.secrets_redacted
                );
            }
            let sync_cb = make_sync_callback(db_path.clone());
            serve_ui_blocking(db_path, port, sync_cb)?;
        }
        Commands::Stats => {
            let store = TraceStore::open(&db_path)?;
            print_stats(&store, &db_path)?;
        }
        Commands::Export {
            format,
            output,
            harness,
            provider,
            min_quality,
            include_proprietary,
            approved_only,
            max_tool_output_chars,
            max_tokens,
            val_ratio,
            limit,
        } => {
            let store = TraceStore::open(&db_path)?;
            let exp_fmt: ExportFormat = format.into();
            // Harbor GRPO only exports user prompts + test verifiers (no model completions),
            // and Universal is a local personal backup/analytics format.
            let allow_prop = include_proprietary
                || matches!(exp_fmt, ExportFormat::HarborGrpo | ExportFormat::Universal);
            let filter = SessionFilter {
                harness,
                provider,
                allow_proprietary: allow_prop,
                min_quality,
                curation_status: if approved_only {
                    Some("approved".into())
                } else {
                    None
                },
                limit,
            };
            let sessions = store.load_full_sessions(&filter)?;
            let opts = ExportOptions {
                max_tool_output_chars: if max_tool_output_chars == 0 {
                    None
                } else {
                    Some(max_tool_output_chars)
                },
                max_est_tokens: max_tokens,
                val_ratio,
            };
            let summary = export_sessions_with_options(&sessions, exp_fmt, &output, &opts)?;
            if let Some(val_p) = &summary.val_output_path {
                println!(
                    "Exported {:?} -> {} train + {} val records (from {} sessions, {} skipped over budget)\n  train: {}\n  val:   {}",
                    format,
                    summary.train_records,
                    summary.val_records,
                    summary.sessions_seen,
                    summary.skipped_over_budget,
                    summary.output_path,
                    val_p
                );
            } else {
                println!(
                    "Exported {:?} -> {} records from {} sessions ({} skipped over budget) to {}",
                    format,
                    summary.records_written,
                    summary.sessions_seen,
                    summary.skipped_over_budget,
                    summary.output_path
                );
            }
            if !allow_prop && summary.sessions_seen == 0 {
                println!(
                    "Note: Only 'open_training' sessions (open-weight/DeepSeek models) are exported by default for SFT/DPO.\n      Use `--format harbor` to extract ToS-safe RL task bundles from all harnesses, or pass `--include-proprietary` for local-only experiments."
                );
            }
        }
        Commands::InstallService { write } => {
            install_systemd_service(write, &db_path)?;
        }
    }

    Ok(())
}

#[derive(Default)]
struct SyncReport {
    sources_checked: usize,
    sessions_updated: usize,
    new_events: usize,
    secrets_redacted: usize,
}

fn run_sync_pass(
    store: &mut TraceStore,
    connectors: &[Box<dyn Connector>],
    redactor: &Redactor,
) -> Result<SyncReport> {
    let mut report = SyncReport::default();
    let mut touched_sessions: HashSet<String> = HashSet::new();
    let mut redacted_per_session: HashMap<String, usize> = HashMap::new();

    for conn in connectors {
        let sources = conn.discover_sources()?;
        for src in sources {
            report.sources_checked += 1;
            let source_uri = src.to_string_lossy().to_string();
            let existing_cursor = store.get_cursor(&source_uri)?;

            let mut batch = match conn.ingest_source(&src, existing_cursor.as_ref()) {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(source = %source_uri, error = %e, "skipping unreadable source");
                    continue;
                }
            };

            // Snapshot live `git HEAD` on recently active sessions BEFORE redacting workspace paths.
            for sess in &mut batch.sessions {
                if sess.git_head_start.is_none() {
                    if let Some(ws) = &sess.workspace_path {
                        if is_recent_timestamp(sess.updated_at.as_deref(), 600) {
                            sess.git_head_start = detect_git_head(ws);
                        }
                    }
                }
                redactor.redact_session(sess);
                touched_sessions.insert(sess.session_id.clone());
            }
            for ev in &mut batch.events {
                let c = redactor.redact_event(ev);
                if c > 0 {
                    report.secrets_redacted += c;
                    *redacted_per_session
                        .entry(ev.session_id.clone())
                        .or_insert(0) += c;
                }
                touched_sessions.insert(ev.session_id.clone());
            }

            if !batch.sessions.is_empty() || !batch.events.is_empty() {
                let (s_cnt, e_cnt) = store.upsert_batch(&batch.sessions, &batch.events)?;
                report.sessions_updated += s_cnt;
                report.new_events += e_cnt;
            }

            // Persist updated cursor if offset or file size advanced.
            let changed_cursor = existing_cursor
                .as_ref()
                .map(|c| c.offset != batch.new_offset || c.last_size != batch.new_size)
                .unwrap_or(true);
            if changed_cursor {
                store.save_cursor(&SourceCursor {
                    source_uri,
                    harness: conn.harness(),
                    offset: batch.new_offset,
                    last_size: batch.new_size,
                    updated_at: Utc::now().to_rfc3339(),
                })?;
            }
        }
    }

    // Re-score quality signals for any sessions touched in this pass.
    for sid in touched_sessions {
        let events = store.load_events_for_session(&sid)?;
        let sec = redacted_per_session.get(&sid).copied().unwrap_or(0);
        let signals = score_session(&sid, &events, sec);
        store.save_signals(&signals)?;
    }

    Ok(report)
}

fn is_recent_timestamp(ts: Option<&str>, window_secs: i64) -> bool {
    let Some(s) = ts else {
        return false;
    };
    let Ok(parsed) = chrono::DateTime::parse_from_rfc3339(s) else {
        return false;
    };
    let age = (Utc::now() - parsed.with_timezone(&Utc)).num_seconds();
    age >= -60 && age <= window_secs
}

fn detect_git_head(workspace: &str) -> Option<String> {
    if !Path::new(workspace).exists() {
        return None;
    }
    let out = std::process::Command::new("git")
        .args(["-C", workspace, "rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.len() >= 7 { Some(sha) } else { None }
}

fn make_sync_callback(db_path: PathBuf) -> reins_ui::SyncCallback {
    Arc::new(move || {
        let mut store = TraceStore::open(&db_path)?;
        let connectors = default_connectors();
        let redactor = Redactor::default();
        let r = run_sync_pass(&mut store, &connectors, &redactor)?;
        Ok(UiSyncResult {
            sources_checked: r.sources_checked,
            sessions_updated: r.sessions_updated,
            new_events: r.new_events,
            secrets_redacted: r.secrets_redacted,
        })
    })
}

fn run_watch(db_path: &Path, debounce: Duration, with_ui: bool, ui_port: u16) -> Result<()> {
    let mut store = TraceStore::open(db_path)?;
    let connectors = default_connectors();
    let redactor = Redactor::default();

    // 1. Always run an initial historical backfill / catch-up pass on startup.
    let init = run_sync_pass(&mut store, &connectors, &redactor)?;
    println!(
        "[startup sync] {} sources | {} sessions | {} new events | {} secrets redacted",
        init.sources_checked, init.sessions_updated, init.new_events, init.secrets_redacted
    );

    let _ui_handle = if with_ui {
        let sync_cb = make_sync_callback(db_path.to_path_buf());
        let handle = spawn_ui_server(db_path.to_path_buf(), ui_port, sync_cb)?;
        println!("Reins Web UI running at http://{}", handle.addr);
        Some(handle)
    } else {
        None
    };

    // 2. Register native OS filesystem watchers for all active harness directories.
    let (tx, rx) = mpsc::channel::<notify::Result<Event>>();
    let mut watcher: RecommendedWatcher = notify::recommended_watcher(tx)?;
    let mut watched_roots = Vec::new();

    for conn in &connectors {
        for root in conn.watch_roots() {
            if root.exists() {
                watcher.watch(&root, RecursiveMode::Recursive)?;
                watched_roots.push(root);
            }
        }
    }

    println!("Watching {} harness roots in real time:", watched_roots.len());
    for r in &watched_roots {
        println!("  - {}", r.display());
    }
    println!("Press Ctrl+C to stop.");

    let mut dirty = false;
    let mut last_event = Instant::now();

    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Ok(_ev)) => {
                dirty = true;
                last_event = Instant::now();
            }
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "filesystem watch error");
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if dirty && last_event.elapsed() >= debounce {
                    dirty = false;
                    match run_sync_pass(&mut store, &connectors, &redactor) {
                        Ok(r) if r.new_events > 0 => {
                            println!(
                                "[{}] +{} events across {} sessions ({} secrets redacted)",
                                Utc::now().format("%H:%M:%S"),
                                r.new_events,
                                r.sessions_updated,
                                r.secrets_redacted
                            );
                        }
                        Ok(_) => {}
                        Err(e) => tracing::error!(error = %e, "incremental sync failed"),
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    Ok(())
}

fn print_stats(store: &TraceStore, db_path: &Path) -> Result<()> {
    let s = store.compute_stats()?;
    println!("=== Reins Universal Store ===");
    println!("Database:         {}", db_path.display());
    println!("Total sessions:   {}", s.total_sessions);
    println!("Total events:     {}", s.total_events);
    println!("Total tool calls: {}", s.total_tool_calls);
    println!("Secrets redacted: {}", s.total_secrets_redacted);
    let total_all = s.total_input_tokens
        + s.total_cache_read_tokens
        + s.total_cache_write_tokens
        + s.total_output_tokens;
    println!(
        "Total tokens:     {} total ({} uncached in / {} cached / {} out)",
        total_all,
        s.total_input_tokens,
        s.total_cache_read_tokens + s.total_cache_write_tokens,
        s.total_output_tokens
    );

    println!("\nBy Harness:");
    for (h, sc, ec) in &s.by_harness {
        println!("  {:<16} {:>5} sessions   {:>7} events", h, sc, ec);
    }

    println!("\nBy Provider & Training Policy:");
    for (p, sc, pol) in &s.by_provider {
        println!("  {:<16} {:>5} sessions   [{}]", p, sc, pol);
    }

    println!("\nTop Models:");
    for (m, sc) in &s.by_model {
        println!("  {:<36} {:>5} sessions", m, sc);
    }
    Ok(())
}

fn install_systemd_service(write: bool, db_path: &Path) -> Result<()> {
    let exe = std::env::current_exe().context("resolving current reins binary path")?;
    let unit = format!(
        "[Unit]\nDescription=Reins Real-Time Agent Trajectory Collector\nAfter=default.target\n\n[Service]\nType=simple\nExecStart={} --db {} watch\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n",
        exe.display(),
        db_path.display()
    );

    if write {
        let dir = dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from(".config"))
            .join("systemd")
            .join("user");
        std::fs::create_dir_all(&dir)?;
        let unit_path = dir.join("reins.service");
        std::fs::write(&unit_path, &unit)?;
        println!("Wrote systemd user unit to {}", unit_path.display());
        println!("Enable & start it with:");
        println!("  systemctl --user daemon-reload");
        println!("  systemctl --user enable --now reins.service");
    } else {
        println!("# Preview (~/.config/systemd/user/reins.service):");
        println!("{}", unit);
        println!("Run with `--write` to install it automatically.");
    }
    Ok(())
}
