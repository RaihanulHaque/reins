//! Local SQLite WAL store for Reins universal trajectories and incremental sync cursors.

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::Path;
use reins_core::{
    CurationStatus, EventPayload, FullSession, HarnessKind, IR_SCHEMA_VERSION, ProviderKind,
    SessionCuration, SessionRecord, SessionSignals, SourceCursor, TokenUsage, TrainingPolicy,
    TrajectoryEvent,
};

pub struct TraceStore {
    conn: Connection,
}

#[derive(Debug, Clone, Default)]
pub struct SessionFilter {
    pub harness: Option<String>,
    pub provider: Option<String>,
    pub allow_proprietary: bool,
    pub min_quality: Option<f32>,
    pub curation_status: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session: SessionRecord,
    pub signals: Option<SessionSignals>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation: Option<SessionCuration>,
}

/// Pre-training dataset health report (token buckets, curation counts, leakage readiness).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PreflightReport {
    pub total_sessions: u64,
    pub open_training_sessions: u64,
    pub approved_sessions: u64,
    pub rejected_sessions: u64,
    pub unreviewed_sessions: u64,
    pub with_test_pass: u64,
    pub with_compaction: u64,
    pub unique_workspaces: u64,
    /// Estimated token buckets across sessions: <8k, 8k-32k, 32k-65k, >65k (truncation risk)
    pub bucket_under_8k: u64,
    pub bucket_8k_32k: u64,
    pub bucket_32k_65k: u64,
    pub bucket_over_65k: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StoreStats {
    pub total_sessions: u64,
    pub total_events: u64,
    pub total_tool_calls: u64,
    pub total_secrets_redacted: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cache_read_tokens: u64,
    pub total_cache_write_tokens: u64,
    pub by_harness: Vec<(String, u64, u64)>,
    pub by_provider: Vec<(String, u64, String)>,
    pub by_model: Vec<(String, u64)>,
}

impl TraceStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating store parent dir {:?}", parent))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("opening SQLite database at {:?}", path))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;
            ",
        )?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    fn migrate(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS cursors (
                source_uri TEXT PRIMARY KEY,
                harness    TEXT NOT NULL,
                offset     INTEGER NOT NULL,
                last_size  INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id        TEXT PRIMARY KEY,
                native_session_id TEXT NOT NULL,
                schema_version    INTEGER NOT NULL,
                harness           TEXT NOT NULL,
                provider          TEXT NOT NULL,
                model             TEXT,
                training_policy   TEXT NOT NULL,
                workspace_path    TEXT,
                git_branch        TEXT,
                git_head_start    TEXT,
                source_uri        TEXT NOT NULL,
                started_at        TEXT,
                updated_at        TEXT,
                title             TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_harness ON sessions(harness);
            CREATE INDEX IF NOT EXISTS idx_sessions_provider ON sessions(provider);

            CREATE TABLE IF NOT EXISTS events (
                event_id     TEXT PRIMARY KEY,
                session_id   TEXT NOT NULL,
                seq          INTEGER NOT NULL,
                timestamp    TEXT,
                model        TEXT,
                provider     TEXT,
                kind         TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                usage_json   TEXT,
                is_sidechain INTEGER NOT NULL DEFAULT 0,
                redacted     INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);

            CREATE TABLE IF NOT EXISTS session_signals (
                session_id             TEXT PRIMARY KEY,
                total_events           INTEGER NOT NULL,
                user_turns             INTEGER NOT NULL,
                assistant_turns        INTEGER NOT NULL,
                tool_calls             INTEGER NOT NULL,
                tool_errors            INTEGER NOT NULL,
                compactions            INTEGER NOT NULL,
                user_corrections       INTEGER NOT NULL,
                secrets_redacted       INTEGER NOT NULL,
                has_test_pass          INTEGER NOT NULL,
                has_test_fail          INTEGER NOT NULL,
                total_input_tokens     INTEGER NOT NULL,
                total_output_tokens    INTEGER NOT NULL,
                total_reasoning_tokens INTEGER NOT NULL,
                total_cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                total_cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                quality_score          REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS session_curation (
                session_id TEXT PRIMARY KEY,
                status     TEXT NOT NULL DEFAULT 'unreviewed',
                tags_json  TEXT NOT NULL DEFAULT '[]',
                notes      TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            ",
        )?;
        // Forward-compatible migration for existing DBs created before cache token columns
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_write_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        Ok(())
    }

    pub fn get_cursor(&self, source_uri: &str) -> Result<Option<SourceCursor>> {
        self.conn
            .query_row(
                "SELECT source_uri, harness, offset, last_size, updated_at FROM cursors WHERE source_uri = ?1",
                params![source_uri],
                |row| {
                    let harness_str: String = row.get(1)?;
                    Ok(SourceCursor {
                        source_uri: row.get(0)?,
                        harness: HarnessKind::from_str_lossy(&harness_str),
                        offset: row.get::<_, i64>(2)? as u64,
                        last_size: row.get::<_, i64>(3)? as u64,
                        updated_at: row.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn save_cursor(&self, cursor: &SourceCursor) -> Result<()> {
        self.conn.execute(
            "
            INSERT INTO cursors (source_uri, harness, offset, last_size, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(source_uri) DO UPDATE SET
                offset = excluded.offset,
                last_size = excluded.last_size,
                updated_at = excluded.updated_at
            ",
            params![
                cursor.source_uri,
                cursor.harness.as_str(),
                cursor.offset as i64,
                cursor.last_size as i64,
                cursor.updated_at,
            ],
        )?;
        // Forward-compatible migration for existing DBs created before cache token columns
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_write_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        Ok(())
    }

    /// Persist a batch of sessions and events atomically inside a single transaction.
    pub fn upsert_batch(
        &mut self,
        sessions: &[SessionRecord],
        events: &[TrajectoryEvent],
    ) -> Result<(usize, usize)> {
        let tx = self.conn.transaction()?;
        let mut sessions_upserted = 0usize;
        let mut events_inserted = 0usize;

        {
            let mut stmt = tx.prepare_cached(
                "
                INSERT INTO sessions (
                    session_id, native_session_id, schema_version, harness, provider, model,
                    training_policy, workspace_path, git_branch, git_head_start,
                    source_uri, started_at, updated_at, title
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                ON CONFLICT(session_id) DO UPDATE SET
                    provider = CASE WHEN excluded.provider != 'unknown' THEN excluded.provider ELSE sessions.provider END,
                    model = COALESCE(excluded.model, sessions.model),
                    training_policy = CASE
                        WHEN excluded.provider != 'unknown' THEN excluded.training_policy
                        ELSE sessions.training_policy
                    END,
                    workspace_path = COALESCE(excluded.workspace_path, sessions.workspace_path),
                    git_branch = COALESCE(excluded.git_branch, sessions.git_branch),
                    git_head_start = COALESCE(sessions.git_head_start, excluded.git_head_start),
                    started_at = COALESCE(sessions.started_at, excluded.started_at),
                    updated_at = COALESCE(excluded.updated_at, sessions.updated_at),
                    title = COALESCE(excluded.title, sessions.title)
                ",
            )?;

            for s in sessions {
                stmt.execute(params![
                    s.session_id,
                    s.native_session_id,
                    s.schema_version as i64,
                    s.harness.as_str(),
                    s.provider.as_str(),
                    s.model,
                    s.training_policy.as_str(),
                    s.workspace_path,
                    s.git_branch,
                    s.git_head_start,
                    s.source_uri,
                    s.started_at,
                    s.updated_at,
                    s.title,
                ])?;
                sessions_upserted += 1;
            }
        }

        {
            let mut stmt = tx.prepare_cached(
                "
                INSERT OR IGNORE INTO events (
                    event_id, session_id, seq, timestamp, model, provider,
                    kind, payload_json, usage_json, is_sidechain, redacted
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                ",
            )?;

            for ev in events {
                let kind = payload_kind(&ev.payload);
                let payload_json = serde_json::to_string(&ev.payload)?;
                let usage_json = ev
                    .usage
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?;
                let changed = stmt.execute(params![
                    ev.event_id,
                    ev.session_id,
                    ev.seq,
                    ev.timestamp,
                    ev.model,
                    ev.provider.as_ref().map(|p| p.as_str()),
                    kind,
                    payload_json,
                    usage_json,
                    if ev.is_sidechain { 1i64 } else { 0i64 },
                    if ev.redacted { 1i64 } else { 0i64 },
                ])?;
                events_inserted += changed;
            }
        }

        tx.commit()?;
        Ok((sessions_upserted, events_inserted))
    }

    pub fn save_signals(&self, sig: &SessionSignals) -> Result<()> {
        self.conn.execute(
            "
            INSERT INTO session_signals (
                session_id, total_events, user_turns, assistant_turns, tool_calls,
                tool_errors, compactions, user_corrections, secrets_redacted,
                has_test_pass, has_test_fail, total_input_tokens, total_output_tokens,
                total_reasoning_tokens, total_cache_read_tokens, total_cache_write_tokens, quality_score
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
            ON CONFLICT(session_id) DO UPDATE SET
                total_events = excluded.total_events,
                user_turns = excluded.user_turns,
                assistant_turns = excluded.assistant_turns,
                tool_calls = excluded.tool_calls,
                tool_errors = excluded.tool_errors,
                compactions = excluded.compactions,
                user_corrections = excluded.user_corrections,
                secrets_redacted = excluded.secrets_redacted,
                has_test_pass = excluded.has_test_pass,
                has_test_fail = excluded.has_test_fail,
                total_input_tokens = excluded.total_input_tokens,
                total_output_tokens = excluded.total_output_tokens,
                total_reasoning_tokens = excluded.total_reasoning_tokens,
                total_cache_read_tokens = excluded.total_cache_read_tokens,
                total_cache_write_tokens = excluded.total_cache_write_tokens,
                quality_score = excluded.quality_score
            ",
            params![
                sig.session_id,
                sig.total_events as i64,
                sig.user_turns as i64,
                sig.assistant_turns as i64,
                sig.tool_calls as i64,
                sig.tool_errors as i64,
                sig.compactions as i64,
                sig.user_corrections as i64,
                sig.secrets_redacted as i64,
                if sig.has_test_pass { 1i64 } else { 0i64 },
                if sig.has_test_fail { 1i64 } else { 0i64 },
                sig.total_input_tokens as i64,
                sig.total_output_tokens as i64,
                sig.total_reasoning_tokens as i64,
                sig.total_cache_read_tokens as i64,
                sig.total_cache_write_tokens as i64,
                sig.quality_score as f64,
            ],
        )?;
        // Forward-compatible migration for existing DBs created before cache token columns
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_write_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        Ok(())
    }

    pub fn load_events_for_session(&self, session_id: &str) -> Result<Vec<TrajectoryEvent>> {
        let mut stmt = self.conn.prepare(
            "
            SELECT event_id, session_id, seq, timestamp, model, provider,
                   payload_json, usage_json, is_sidechain, redacted
            FROM events
            WHERE session_id = ?1
            ORDER BY seq ASC, rowid ASC
            ",
        )?;
        let rows = stmt.query_map(params![session_id], |row| {
            let payload_str: String = row.get(6)?;
            let usage_str: Option<String> = row.get(7)?;
            let provider_str: Option<String> = row.get(5)?;
            let payload: EventPayload = serde_json::from_str(&payload_str)
                .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
            let usage: Option<TokenUsage> = match usage_str {
                Some(u) => Some(
                    serde_json::from_str(&u)
                        .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
                ),
                None => None,
            };
            Ok(TrajectoryEvent {
                event_id: row.get(0)?,
                session_id: row.get(1)?,
                seq: row.get(2)?,
                timestamp: row.get(3)?,
                model: row.get(4)?,
                provider: provider_str.map(|p| ProviderKind::from_str_lossy(&p)),
                payload,
                usage,
                is_sidechain: row.get::<_, i64>(8)? != 0,
                redacted: row.get::<_, i64>(9)? != 0,
            })
        })?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn save_curation(&self, cur: &SessionCuration) -> Result<()> {
        let tags_json = serde_json::to_string(&cur.tags)?;
        let updated_at = cur
            .updated_at
            .clone()
            .unwrap_or_else(|| chrono::Utc::now().to_rfc3339());
        self.conn.execute(
            "
            INSERT INTO session_curation (session_id, status, tags_json, notes, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(session_id) DO UPDATE SET
                status = excluded.status,
                tags_json = excluded.tags_json,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            ",
            params![
                cur.session_id,
                cur.status.as_str(),
                tags_json,
                cur.notes,
                updated_at,
            ],
        )?;
        // Forward-compatible migration for existing DBs created before cache token columns
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = self.conn.execute(
            "ALTER TABLE session_signals ADD COLUMN total_cache_write_tokens INTEGER NOT NULL DEFAULT 0",
            [],
        );
        Ok(())
    }

    pub fn compute_preflight(&self) -> Result<PreflightReport> {
        let mut r = PreflightReport::default();
        r.total_sessions = self
            .conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get::<_, i64>(0))?
            as u64;
        r.open_training_sessions = self.conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE training_policy = 'open_training'",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;
        r.approved_sessions = self.conn.query_row(
            "SELECT COUNT(*) FROM session_curation WHERE status = 'approved'",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;
        r.rejected_sessions = self.conn.query_row(
            "SELECT COUNT(*) FROM session_curation WHERE status = 'rejected'",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;
        r.unreviewed_sessions = r
            .total_sessions
            .saturating_sub(r.approved_sessions + r.rejected_sessions);
        r.with_test_pass = self.conn.query_row(
            "SELECT COUNT(*) FROM session_signals WHERE has_test_pass = 1",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;
        r.with_compaction = self.conn.query_row(
            "SELECT COUNT(*) FROM session_signals WHERE compactions > 0",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;
        r.unique_workspaces = self.conn.query_row(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(workspace_path, ''), session_id)) FROM sessions",
            [],
            |row| row.get::<_, i64>(0),
        )? as u64;

        // Estimate per-session token footprint (prefers actual token counters, falls back to char/4).
        let mut stmt = self.conn.prepare(
            "
            SELECT s.session_id,
                   COALESCE(g.total_output_tokens, 0),
                   (SELECT COALESCE(SUM(LENGTH(payload_json)), 0) FROM events e WHERE e.session_id = s.session_id)
            FROM sessions s
            LEFT JOIN session_signals g ON g.session_id = s.session_id
            ",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, i64>(1)? as u64,
                row.get::<_, i64>(2)? as u64,
            ))
        })?;
        for row in rows {
            let (out_toks, chars) = row?;
            let est_tokens = (chars / 4).max(out_toks);
            if est_tokens < 8_000 {
                r.bucket_under_8k += 1;
            } else if est_tokens < 32_000 {
                r.bucket_8k_32k += 1;
            } else if est_tokens < 65_536 {
                r.bucket_32k_65k += 1;
            } else {
                r.bucket_over_65k += 1;
            }
        }
        Ok(r)
    }

    pub fn load_session_summaries(&self, filter: &SessionFilter) -> Result<Vec<SessionSummary>> {
        let mut sql = String::from(
            "
            SELECT s.session_id, s.native_session_id, s.schema_version, s.harness, s.provider,
                   s.model, s.training_policy, s.workspace_path, s.git_branch, s.git_head_start,
                   s.source_uri, s.started_at, s.updated_at, s.title,
                   g.total_events, g.user_turns, g.assistant_turns, g.tool_calls, g.tool_errors,
                   g.compactions, g.user_corrections, g.secrets_redacted, g.has_test_pass,
                   g.has_test_fail, g.total_input_tokens, g.total_output_tokens,
                   g.total_reasoning_tokens, g.quality_score,
                   c.status, c.tags_json, c.notes, c.updated_at
            FROM sessions s
            LEFT JOIN session_signals g ON g.session_id = s.session_id
            LEFT JOIN session_curation c ON c.session_id = s.session_id
            WHERE 1=1
            ",
        );

        let mut bind_vals: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(h) = &filter.harness {
            sql.push_str(" AND s.harness = ?");
            bind_vals.push(rusqlite::types::Value::Text(h.clone()));
        }
        if let Some(p) = &filter.provider {
            sql.push_str(" AND s.provider = ?");
            bind_vals.push(rusqlite::types::Value::Text(p.clone()));
        }
        if !filter.allow_proprietary {
            sql.push_str(" AND s.training_policy = 'open_training'");
        }
        if let Some(mq) = filter.min_quality {
            sql.push_str(" AND COALESCE(g.quality_score, 0.0) >= ?");
            bind_vals.push(rusqlite::types::Value::Real(mq as f64));
        }
        if let Some(cs) = &filter.curation_status {
            sql.push_str(" AND COALESCE(c.status, 'unreviewed') = ?");
            bind_vals.push(rusqlite::types::Value::Text(cs.clone()));
        }
        sql.push_str(" ORDER BY COALESCE(s.updated_at, s.started_at, s.session_id) DESC");
        if let Some(lim) = filter.limit {
            sql.push_str(&format!(" LIMIT {}", lim));
        }

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(bind_vals), |row| {
            let harness_str: String = row.get(3)?;
            let provider_str: String = row.get(4)?;
            let policy_str: String = row.get(6)?;
            let session = SessionRecord {
                session_id: row.get(0)?,
                native_session_id: row.get(1)?,
                schema_version: row.get::<_, i64>(2).unwrap_or(IR_SCHEMA_VERSION as i64) as u32,
                harness: HarnessKind::from_str_lossy(&harness_str),
                provider: ProviderKind::from_str_lossy(&provider_str),
                model: row.get(5)?,
                training_policy: TrainingPolicy::from_str_lossy(&policy_str),
                workspace_path: row.get(7)?,
                git_branch: row.get(8)?,
                git_head_start: row.get(9)?,
                source_uri: row.get(10)?,
                started_at: row.get(11)?,
                updated_at: row.get(12)?,
                title: row.get(13)?,
            };

            let signals = match row.get::<_, Option<i64>>(14)? {
                Some(total_events) => Some(SessionSignals {
                    session_id: session.session_id.clone(),
                    total_events: total_events as usize,
                    user_turns: row.get::<_, i64>(15)? as usize,
                    assistant_turns: row.get::<_, i64>(16)? as usize,
                    tool_calls: row.get::<_, i64>(17)? as usize,
                    tool_errors: row.get::<_, i64>(18)? as usize,
                    compactions: row.get::<_, i64>(19)? as usize,
                    user_corrections: row.get::<_, i64>(20)? as usize,
                    secrets_redacted: row.get::<_, i64>(21)? as usize,
                    has_test_pass: row.get::<_, i64>(22)? != 0,
                    has_test_fail: row.get::<_, i64>(23)? != 0,
                    total_input_tokens: row.get::<_, i64>(24)? as u64,
                    total_output_tokens: row.get::<_, i64>(25)? as u64,
                    total_reasoning_tokens: row.get::<_, i64>(26)? as u64,
                    total_cache_read_tokens: 0,
                    total_cache_write_tokens: 0,
                    quality_score: row.get::<_, f64>(27)? as f32,
                }),
                None => None,
            };

            let curation = match row.get::<_, Option<String>>(28)? {
                Some(status_str) => {
                    let tags_str: String = row.get::<_, Option<String>>(29)?.unwrap_or_else(|| "[]".into());
                    let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
                    Some(SessionCuration {
                        session_id: session.session_id.clone(),
                        status: CurationStatus::from_str_lossy(&status_str),
                        tags,
                        notes: row.get::<_, Option<String>>(30)?.unwrap_or_default(),
                        updated_at: row.get(31)?,
                    })
                }
                None => None,
            };

            Ok(SessionSummary {
                session,
                signals,
                curation,
            })
        })?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }

    pub fn load_single_session(&self, session_id: &str) -> Result<Option<FullSession>> {
        let mut stmt = self.conn.prepare(
            "
            SELECT s.session_id, s.native_session_id, s.schema_version, s.harness, s.provider,
                   s.model, s.training_policy, s.workspace_path, s.git_branch, s.git_head_start,
                   s.source_uri, s.started_at, s.updated_at, s.title,
                   g.total_events, g.user_turns, g.assistant_turns, g.tool_calls, g.tool_errors,
                   g.compactions, g.user_corrections, g.secrets_redacted, g.has_test_pass,
                   g.has_test_fail, g.total_input_tokens, g.total_output_tokens,
                   g.total_reasoning_tokens, g.quality_score,
                   c.status, c.tags_json, c.notes, c.updated_at
            FROM sessions s
            LEFT JOIN session_signals g ON g.session_id = s.session_id
            LEFT JOIN session_curation c ON c.session_id = s.session_id
            WHERE s.session_id = ?1
            ",
        )?;
        let summary = stmt
            .query_row(params![session_id], |row| {
                let harness_str: String = row.get(3)?;
                let provider_str: String = row.get(4)?;
                let policy_str: String = row.get(6)?;
                let session = SessionRecord {
                    session_id: row.get(0)?,
                    native_session_id: row.get(1)?,
                    schema_version: row.get::<_, i64>(2).unwrap_or(IR_SCHEMA_VERSION as i64) as u32,
                    harness: HarnessKind::from_str_lossy(&harness_str),
                    provider: ProviderKind::from_str_lossy(&provider_str),
                    model: row.get(5)?,
                    training_policy: TrainingPolicy::from_str_lossy(&policy_str),
                    workspace_path: row.get(7)?,
                    git_branch: row.get(8)?,
                    git_head_start: row.get(9)?,
                    source_uri: row.get(10)?,
                    started_at: row.get(11)?,
                    updated_at: row.get(12)?,
                    title: row.get(13)?,
                };
                let signals = match row.get::<_, Option<i64>>(14)? {
                    Some(total_events) => Some(SessionSignals {
                        session_id: session.session_id.clone(),
                        total_events: total_events as usize,
                        user_turns: row.get::<_, i64>(15)? as usize,
                        assistant_turns: row.get::<_, i64>(16)? as usize,
                        tool_calls: row.get::<_, i64>(17)? as usize,
                        tool_errors: row.get::<_, i64>(18)? as usize,
                        compactions: row.get::<_, i64>(19)? as usize,
                        user_corrections: row.get::<_, i64>(20)? as usize,
                        secrets_redacted: row.get::<_, i64>(21)? as usize,
                        has_test_pass: row.get::<_, i64>(22)? != 0,
                        has_test_fail: row.get::<_, i64>(23)? != 0,
                        total_input_tokens: row.get::<_, i64>(24)? as u64,
                        total_output_tokens: row.get::<_, i64>(25)? as u64,
                        total_reasoning_tokens: row.get::<_, i64>(26)? as u64,
                        total_cache_read_tokens: 0,
                        total_cache_write_tokens: 0,
                        quality_score: row.get::<_, f64>(27)? as f32,
                    }),
                    None => None,
                };
                let curation = match row.get::<_, Option<String>>(28)? {
                    Some(status_str) => {
                        let tags_str: String =
                            row.get::<_, Option<String>>(29)?.unwrap_or_else(|| "[]".into());
                        let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
                        Some(SessionCuration {
                            session_id: session.session_id.clone(),
                            status: CurationStatus::from_str_lossy(&status_str),
                            tags,
                            notes: row.get::<_, Option<String>>(30)?.unwrap_or_default(),
                            updated_at: row.get(31)?,
                        })
                    }
                    None => None,
                };
                Ok(SessionSummary {
                    session,
                    signals,
                    curation,
                })
            })
            .optional()?;

        match summary {
            Some(sum) => {
                let events = self.load_events_for_session(&sum.session.session_id)?;
                Ok(Some(FullSession {
                    session: sum.session,
                    events,
                    signals: sum.signals,
                    curation: sum.curation,
                }))
            }
            None => Ok(None),
        }
    }

    pub fn load_full_sessions(&self, filter: &SessionFilter) -> Result<Vec<FullSession>> {
        let summaries = self.load_session_summaries(filter)?;
        let mut sessions = Vec::with_capacity(summaries.len());
        for sum in summaries {
            let events = self.load_events_for_session(&sum.session.session_id)?;
            sessions.push(FullSession {
                session: sum.session,
                events,
                signals: sum.signals,
                curation: sum.curation,
            });
        }
        Ok(sessions)
    }

    pub fn list_all_session_ids(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT session_id FROM sessions")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        let mut ids = Vec::new();
        for r in rows {
            ids.push(r?);
        }
        Ok(ids)
    }

    pub fn compute_stats(&self) -> Result<StoreStats> {
        let mut stats = StoreStats::default();
        stats.total_sessions = self
            .conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get::<_, i64>(0))?
            as u64;
        stats.total_events = self
            .conn
            .query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, i64>(0))?
            as u64;
        let (tc, sec, inp, out, cr, cw): (i64, i64, i64, i64, i64, i64) = self.conn.query_row(
            "SELECT COALESCE(SUM(tool_calls),0), COALESCE(SUM(secrets_redacted),0),
                    COALESCE(SUM(total_input_tokens),0), COALESCE(SUM(total_output_tokens),0),
                    COALESCE(SUM(total_cache_read_tokens),0), COALESCE(SUM(total_cache_write_tokens),0)
             FROM session_signals",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )?;
        stats.total_tool_calls = tc as u64;
        stats.total_secrets_redacted = sec as u64;
        stats.total_input_tokens = inp as u64;
        stats.total_output_tokens = out as u64;
        stats.total_cache_read_tokens = cr as u64;
        stats.total_cache_write_tokens = cw as u64;

        {
            let mut stmt = self.conn.prepare(
                "
                SELECT s.harness, COUNT(DISTINCT s.session_id), COUNT(e.event_id)
                FROM sessions s
                LEFT JOIN events e ON e.session_id = s.session_id
                GROUP BY s.harness
                ORDER BY COUNT(DISTINCT s.session_id) DESC
                ",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)? as u64,
                    r.get::<_, i64>(2)? as u64,
                ))
            })?;
            for r in rows {
                stats.by_harness.push(r?);
            }
        }

        {
            let mut stmt = self.conn.prepare(
                "
                SELECT provider, COUNT(*), training_policy
                FROM sessions
                GROUP BY provider, training_policy
                ORDER BY COUNT(*) DESC
                ",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)? as u64,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for r in rows {
                stats.by_provider.push(r?);
            }
        }

        {
            let mut stmt = self.conn.prepare(
                "
                SELECT COALESCE(model, '<unknown>'), COUNT(*)
                FROM sessions
                GROUP BY COALESCE(model, '<unknown>')
                ORDER BY COUNT(*) DESC
                LIMIT 12
                ",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
            })?;
            for r in rows {
                stats.by_model.push(r?);
            }
        }

        Ok(stats)
    }
}

fn payload_kind(p: &EventPayload) -> &'static str {
    match p {
        EventPayload::System { .. } => "system",
        EventPayload::User { .. } => "user",
        EventPayload::Thinking { .. } => "thinking",
        EventPayload::Assistant { .. } => "assistant",
        EventPayload::ToolCall { .. } => "tool_call",
        EventPayload::ToolResult { .. } => "tool_result",
        EventPayload::Compaction { .. } => "compaction",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_db(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("reins_store_test_{}_{}.db", name, nanos))
    }

    #[test]
    fn roundtrip_cursors_sessions_filters_and_stats() {
        let db = temp_db("roundtrip");
        let mut store = TraceStore::open(&db).unwrap();

        let cur = SourceCursor {
            source_uri: "/tmp/a.jsonl".into(),
            harness: HarnessKind::ClaudeCode,
            offset: 128,
            last_size: 256,
            updated_at: "2026-12-08T00:00:00Z".into(),
        };
        store.save_cursor(&cur).unwrap();
        let got = store.get_cursor("/tmp/a.jsonl").unwrap().unwrap();
        assert_eq!(got.offset, 128);
        assert_eq!(got.last_size, 256);

        let s_prop = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id: "sess_prop".into(),
            native_session_id: "p1".into(),
            harness: HarnessKind::ClaudeCode,
            provider: ProviderKind::Anthropic,
            model: Some("claude-opus-5-5".into()),
            training_policy: TrainingPolicy::TaskAndEvalOnly,
            workspace_path: Some("/home/user/app".into()),
            git_branch: Some("main".into()),
            git_head_start: None,
            source_uri: "/tmp/a.jsonl".into(),
            started_at: Some("2026-12-08T00:00:00Z".into()),
            updated_at: Some("2026-12-08T00:01:00Z".into()),
            title: Some("Fix parser".into()),
        };
        let s_open = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id: "sess_open".into(),
            native_session_id: "o1".into(),
            harness: HarnessKind::OpenCode,
            provider: ProviderKind::DeepSeek,
            model: Some("deepseek-v4.1-flash-free".into()),
            training_policy: TrainingPolicy::OpenTraining,
            workspace_path: Some("/home/user/app".into()),
            git_branch: None,
            git_head_start: None,
            source_uri: "/tmp/opencode.db".into(),
            started_at: Some("2026-12-08T00:02:00Z".into()),
            updated_at: Some("2026-12-08T00:03:00Z".into()),
            title: None,
        };
        let evs = vec![
            TrajectoryEvent {
                event_id: "e1".into(),
                session_id: "sess_prop".into(),
                seq: 1,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::User { content: "Hi".into() },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
            TrajectoryEvent {
                event_id: "e2".into(),
                session_id: "sess_open".into(),
                seq: 1,
                timestamp: None,
                model: Some("deepseek-v4.1-flash-free".into()),
                provider: Some(ProviderKind::DeepSeek),
                payload: EventPayload::Assistant { content: "Hello".into() },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
        ];

        let (sc, ec) = store.upsert_batch(&[s_prop.clone(), s_open.clone()], &evs).unwrap();
        assert_eq!(sc, 2);
        assert_eq!(ec, 2);

        // Idempotent re-insert inserts 0 new events.
        let (_, ec2) = store.upsert_batch(&[s_prop, s_open], &evs).unwrap();
        assert_eq!(ec2, 0);

        // Default filter excludes proprietary sessions.
        let open_only = store.load_full_sessions(&SessionFilter::default()).unwrap();
        assert_eq!(open_only.len(), 1);
        assert_eq!(open_only[0].session.session_id, "sess_open");

        // Allowing proprietary returns both.
        let all = store
            .load_full_sessions(&SessionFilter {
                allow_proprietary: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(all.len(), 2);

        let stats = store.compute_stats().unwrap();
        assert_eq!(stats.total_sessions, 2);
        assert_eq!(stats.total_events, 2);

        let _ = std::fs::remove_file(&db);
        let _ = std::fs::remove_file(format!("{}-wal", db.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db.display()));
    }
}
