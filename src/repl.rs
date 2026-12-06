use crate::agent;
use crate::config::Config;
use crate::context::Context;
use crate::llm::LlmClient;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn run(
    cfg: &Config,
    llm: &LlmClient,
    ctx: &mut Context,
    startup_dir: &Path,
    interrupted: &AtomicBool,
) {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        interrupted.store(false, Ordering::Relaxed);
        print!("> ");
        let _ = io::stdout().flush();

        let Some(input) = read_entry(&mut reader, &mut line, interrupted) else {
            break;
        };

        let trimmed = input.trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }

        match trimmed {
            "/clear" => {
                ctx.clear();
                println!("[cleared]");
                continue;
            }
            "/exit" | "/quit" => break,
            _ => {}
        }

        agent::run_turn(input, cfg, llm, ctx, startup_dir, interrupted);
    }
}

fn read_entry<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    interrupted: &AtomicBool,
) -> Option<String> {
    buf.clear();
    match reader.read_line(buf) {
        Ok(0) => {
            if interrupted.swap(false, Ordering::Relaxed) {
                println!();
                return Some(String::new());
            }
            return None;
        }
        Ok(_) => {}
        Err(_) => {
            if interrupted.swap(false, Ordering::Relaxed) {
                println!();
                return Some(String::new());
            }
            return None;
        }
    }

    let first = strip_newline(buf);

    // Block multiline mode: """ ... """
    if let Some(after_open) = first.trim_start().strip_prefix("\"\"\"") {
        if after_open.ends_with("\"\"\"") && after_open.len() >= 3 {
            return Some(after_open[..after_open.len() - 3].to_owned());
        }
        let mut acc = String::new();
        if !after_open.is_empty() {
            acc.push_str(after_open);
            acc.push('\n');
        }
        loop {
            buf.clear();
            match reader.read_line(buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let seg = strip_newline(buf);
                    if seg.trim_end().ends_with("\"\"\"") {
                        let trimmed_end = seg.trim_end();
                        let content_part = &trimmed_end[..trimmed_end.len() - 3];
                        if !content_part.is_empty() {
                            acc.push_str(content_part);
                        } else if acc.ends_with('\n') {
                            acc.pop();
                        }
                        break;
                    }
                    acc.push_str(seg);
                    acc.push('\n');
                }
            }
        }
        return Some(acc);
    }

    // Backslash line continuation: trailing '\'
    if let Some(prefix) = first.strip_suffix('\\') {
        let mut acc = String::from(prefix);
        acc.push('\n');
        loop {
            buf.clear();
            match reader.read_line(buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let seg = strip_newline(buf);
                    if let Some(p) = seg.strip_suffix('\\') {
                        acc.push_str(p);
                        acc.push('\n');
                    } else {
                        acc.push_str(seg);
                        break;
                    }
                }
            }
        }
        return Some(acc);
    }

    Some(first.to_owned())
}

fn strip_newline(s: &str) -> &str {
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}
