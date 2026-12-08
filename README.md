# Reins

**Universal local coding-agent trajectory collector & harness-adapter dataset builder in Rust.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](https://www.rust-lang.org)

`reins` turns your real day-to-day coding agent sessions (Claude Code, Antigravity, OpenCode, Pi, Codex CLI, and more) into clean, secret-scrubbed, ML-ready datasets for **GRPO harness adapters**, **SFT**, **DPO**, and **personal evaluations**—all from a single local-first Rust binary with a built-in Web UI.

Inspired by Hugging Face’s [*Harness Adapters for All, Now!*](https://huggingface.co/blog/harness-adapters-for-all).

---

## Why Reins?

Every coding harness stores its logs in a different place and format (append-only JSONL, SQLite, nested tool schemas), full of sensitive `.env` secrets, massive terminal dumps, and noisy dead ends.

Reins implements a **"Store Once, Export Many"** architecture:

```text
  Claude Code (JSONL)  ──┐
  Antigravity (JSONL)  ──┤                          ┌──▶ Harbor GRPO Bundles (Dockerfile + reward.txt + rubric)
  OpenCode (SQLite)    ──┼──▶ Redact & Score ──▶ SQLite WAL ──┼──▶ SFT JSONL (TRL / Unsloth OpenAI Messages)
  Pi (JSONL)           ──┤   (Universal IR)         ├──▶ DPO JSONL (TRL Conversational Preference Pairs)
  Codex CLI (JSONL)    ──┘                          └──▶ Universal IR JSONL (DuckDB / Polars / HF Datasets)
```

* **Backfill + Real-Time Sync:** Run `reins sync` once to backfill all historical sessions, then run `reins watch` (using OS-native `inotify`/`FSEvents`) to capture new turns day-to-day via incremental byte-offset and SQLite `rowid` cursors—zero duplicates, safe against partial line writes and log rotation.
* **Local-First Secret & PII Redaction:** Automatically scrubs Anthropic, OpenAI, Google, GitHub, Hugging Face, and AWS keys, Bearer tokens, JWTs, PEM private keys, `.env` secrets, and local `$HOME` paths **before** anything is written to SQLite.
* **Provider & Training Policy Guardrails:** Separates **Harness** from **Provider/Model** and tags sessions as `open_training` (open-weight/DeepSeek models) vs. `task_and_eval_only` (proprietary providers). By default, SFT/DPO exports only include `open_training` completions, while **Harbor GRPO** exports only your prompts & verifiers (zero proprietary completions).
* **Built-In Web UI (`reins ui`):** Zero-dependency dark-mode dashboard bundled right inside the binary (`127.0.0.1:7842`) with preflight token-length buckets (`<8k`, `8k–32k`, `32k–65k`, `>65k`), human-in-the-loop **Approve / Reject / Tag** curation, a step-by-step trajectory inspector, and one-click dataset export.

---

## Supported Harnesses

| Harness | Default Local Source | Incremental Cursor |
| :--- | :--- | :--- |
| **Claude Code** | `~/.claude/projects/**/*.jsonl` | File byte offset |
| **Antigravity** | `~/.gemini/antigravity/brain/**/.system_generated/logs/transcript_full.jsonl` | File byte offset |
| **OpenCode** | `~/.local/share/opencode/opencode.db` | SQLite `rowid` |
| **Pi** | `~/.pi/**/*.jsonl` | File byte offset |
| **Codex CLI** | `~/.codex/sessions/**/*.jsonl` | File byte offset |

*Adding a new harness only requires implementing the `Connector` trait in `reins-core`.*

---

## Quick Start

### 1. Build from Source

Requires Rust 1.85+ (uses bundled SQLite via `rusqlite`, so no system `libsqlite3-dev` is needed):

```bash
git clone https://github.com/RaihanulHaque/reins.git
cd reins
cargo build --release
```

### 2. Backfill Historical Logs & Check Stats

```bash
# Scan all local harnesses and populate ~/.local/share/reins/traces.db
./target/release/reins sync

# View breakdown by harness, provider, training policy, and model
./target/release/reins stats
```

### 3. Launch the Real-Time Collector + Web UI

```bash
# Starts real-time file watching AND serves the local dashboard at http://127.0.0.1:7842
./target/release/reins watch --ui
```

Or run the Web UI standalone:

```bash
./target/release/reins ui --port 7842
```

### 4. Export Datasets

```bash
# Harbor GRPO RL task bundles (with Dockerfile, reward.txt verifier, & non-coding rubric.json)
./target/release/reins export --format harbor -o ./exports/harbor_tasks

# Leak-free workspace-grouped 85/15 train/val split for SFT (TRL / Unsloth ready)
./target/release/reins export --format sft --val-ratio 0.15 --max-tool-output-chars 8000 -o ./exports/sft.jsonl

# TRL Conversational DPO preference pairs (mined from tool-error recoveries & user corrections)
./target/release/reins export --format dpo --approved-only -o ./exports/dpo.jsonl

# Full redacted Universal Canonical IR backup (for DuckDB / Polars / analytics)
./target/release/reins export --format universal -o ./exports/universal.jsonl
```

### 5. Run Day-to-Day as a Background Service (Linux)

```bash
./target/release/reins install-service --write
systemctl --user daemon-reload
systemctl --user enable --now reins.service
```

---

## Exporter Details

* **SFT (`--format sft`):** Emits OpenAI Messages / ChatML JSONL (`system`, `user`, `assistant` with `reasoning_content` & `tool_calls`, `tool`). Features FIFO `tool_call_id` matching for harnesses without native result IDs, head+tail truncation for huge shell outputs, sidechain filtering, and clean truncation at context-compaction boundaries.
* **DPO (`--format dpo`):** Emits TRL `DPOTrainer`-compatible conversational pairs (`{prompt, chosen, rejected, reason}`) with full tool-inclusive prompt context, automatically mined from failed→recovered tool calls and user-correction turns.
* **Harbor GRPO (`--format harbor`):** Generates OpenEnv/Harbor task directories containing `instruction.md` (your prompt only), `task.toml` (with live-captured `git_head_start`), `environment/Dockerfile` (auto-detected Rust/Python/Node/Go/Ubuntu stack), `tests/test.sh` writing `1`/`0` to `/logs/verifier/reward.txt`, and `tests/rubric.json` for non-unit-test tasks.
* **Leak-Free Splits (`--val-ratio`):** Deterministically hashes `workspace_path` so all sessions from the same repository stay on one side of the train/validation boundary.

---

## Workspace Structure

| Crate | Description |
| :--- | :--- |
| `crates/reins-core` | Universal Canonical IR (`SessionRecord`, `TrajectoryEvent`, `EventPayload`, `SessionCuration`), `TrainingPolicy`, `CanonicalToolKind`, `Connector` trait |
| `crates/reins-store` | Local SQLite WAL persistence, incremental cursors, stats, and preflight token-bucket analytics |
| `crates/reins-connectors` | Incremental connectors for Claude Code, Antigravity, OpenCode, Pi, and Codex CLI |
| `crates/reins-sanitize` | Regex secret/PII redactor, home-path anonymizer, and heuristic trajectory quality scorer |
| `crates/reins-exporters` | Production `universal`, `sft`, `dpo`, and `harbor` GRPO exporters with leak-free splits |
| `crates/reins-ui` | Embedded localhost HTTP API (`tiny_http`) and zero-dependency single-page Web UI |
| `crates/reins-cli` | `reins` CLI binary (`sync`, `watch`, `ui`, `stats`, `export`, `install-service`) |

---

## Testing

```bash
cargo test --workspace
```

Set `REINS_HOME=/path/to/sandbox` to test against isolated fixture directories without touching your personal logs.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
