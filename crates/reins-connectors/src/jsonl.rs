//! Incremental line-oriented JSONL reader safe for live-appended log files.

use anyhow::Result;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;

pub struct IncrementalLines {
    pub lines: Vec<(u64, String)>,
    pub new_offset: u64,
    pub file_size: u64,
}

/// Read complete newline-terminated lines starting from `start_offset`.
/// Incomplete trailing writes (no `\n` yet) are left unconsumed so real-time watching
/// never parses half-written JSON lines.
pub fn read_new_lines(path: &Path, start_offset: u64) -> Result<IncrementalLines> {
    let mut file = File::open(path)?;
    let file_size = file.metadata()?.len();

    // If the file was truncated/rotated, start over from byte 0.
    let mut offset = if file_size < start_offset {
        0
    } else {
        start_offset
    };

    if offset == file_size {
        return Ok(IncrementalLines {
            lines: Vec::new(),
            new_offset: offset,
            file_size,
        });
    }

    file.seek(SeekFrom::Start(offset))?;
    let mut reader = BufReader::new(file);
    let mut lines = Vec::new();
    let mut buf = String::new();

    loop {
        buf.clear();
        let bytes_read = reader.read_line(&mut buf)?;
        if bytes_read == 0 {
            break;
        }
        // Only advance cursor past complete lines (or accept final line if file hasn't grown?
        // Safe rule: wait for '\n' so we never split mid-write during live streaming).
        if !buf.ends_with('\n') {
            break;
        }
        let line_offset = offset;
        offset += bytes_read as u64;
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            lines.push((line_offset, trimmed.to_string()));
        }
    }

    Ok(IncrementalLines {
        lines,
        new_offset: offset,
        file_size,
    })
}
