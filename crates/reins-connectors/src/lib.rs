//! Built-in harness connectors registry.

pub mod antigravity;
pub mod claude_code;
pub mod codex;
pub mod jsonl;
pub mod opencode;
pub mod pi;

use std::path::PathBuf;
use reins_core::Connector;

/// Build the default set of harness connectors.
/// Honors `REINS_HOME` when set (handy for sandboxed tests and multi-profile setups).
pub fn default_connectors() -> Vec<Box<dyn Connector>> {
    if let Ok(home) = std::env::var("REINS_HOME") {
        let base = PathBuf::from(home);
        return vec![
            Box::new(claude_code::ClaudeCodeConnector::with_root(
                base.join(".claude").join("projects"),
            )),
            Box::new(antigravity::AntigravityConnector::with_root(
                base.join(".gemini").join("antigravity").join("brain"),
            )),
            Box::new(opencode::OpenCodeConnector::with_db_path(
                base.join(".local")
                    .join("share")
                    .join("opencode")
                    .join("opencode.db"),
            )),
            Box::new(pi::PiConnector::with_root(base.join(".pi"))),
            Box::new(codex::CodexConnector::with_root(
                base.join(".codex").join("sessions"),
            )),
        ];
    }

    vec![
        Box::new(claude_code::ClaudeCodeConnector::default_home()),
        Box::new(antigravity::AntigravityConnector::default_home()),
        Box::new(opencode::OpenCodeConnector::default_home()),
        Box::new(pi::PiConnector::default_home()),
        Box::new(codex::CodexConnector::default_home()),
    ]
}
