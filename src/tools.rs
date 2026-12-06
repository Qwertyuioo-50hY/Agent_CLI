use crate::config::ToolsConfig;
use crate::context::ObsStore;
use serde_json::Value;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub const TOOLS_SCHEMA_JSON: &str = r#"[
  {
    "type": "function",
    "function": {
      "name": "run_shell",
      "description": "Execute a shell command in the startup working directory and return exit code and output.",
      "parameters": {
        "type": "object",
        "properties": {
          "cmd": { "type": "string", "description": "Shell command to execute" }
        },
        "required": ["cmd"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "Read a file with 1-based line numbers.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": { "type": "string", "description": "File path (relative to startup dir or absolute)" }
        },
        "required": ["path"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "write_file",
      "description": "Create or overwrite an entire file.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": { "type": "string", "description": "File path" },
          "content": { "type": "string", "description": "Full file content" }
        },
        "required": ["path", "content"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "edit_file",
      "description": "Replace a unique text snippet in an existing file without rewriting the whole file.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": { "type": "string", "description": "File path" },
          "old": { "type": "string", "description": "Exact existing text to find (must match once)" },
          "new": { "type": "string", "description": "Replacement text" }
        },
        "required": ["path", "old", "new"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "expand_obs",
      "description": "Read lines or search inside a folded observation [obs#id].",
      "parameters": {
        "type": "object",
        "properties": {
          "id": { "type": "integer", "description": "Observation id from [obs#id]" },
          "start": { "type": "integer", "description": "1-based start line (optional, default 1)" },
          "end": { "type": "integer", "description": "1-based inclusive end line (optional)" },
          "grep": { "type": "string", "description": "Substring filter to match lines (optional)" }
        },
        "required": ["id"]
      }
    }
  }
]"#;

pub struct ToolResult {
    pub output: String,
    pub hint: String,
    pub foldable: bool,
    pub numbered: bool,
}

pub fn execute(
    name: &str,
    args: &Value,
    cfg: &ToolsConfig,
    startup_dir: &Path,
    obs: &ObsStore,
    interrupted: &AtomicBool,
) -> ToolResult {
    match name {
        "run_shell" => run_shell(args, cfg, startup_dir, interrupted),
        "read_file" => read_file(args, startup_dir),
        "write_file" => write_file(args, startup_dir),
        "edit_file" => edit_file(args, startup_dir),
        "expand_obs" => expand_obs(args, obs),
        _ => ToolResult {
            output: format!("error: unknown tool '{name}'"),
            hint: String::new(),
            foldable: false,
            numbered: false,
        },
    }
}

fn resolve_path(startup_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        startup_dir.join(p)
    }
}

fn run_shell(
    args: &Value,
    cfg: &ToolsConfig,
    startup_dir: &Path,
    interrupted: &AtomicBool,
) -> ToolResult {
    let Some(cmd_str) = args.get("cmd").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'cmd'".to_owned(),
            hint: String::new(),
            foldable: false,
            numbered: false,
        };
    };

    let hint = short_hint(cmd_str, 32);
    let mut cmd = Command::new(&cfg.shell[0]);
    if cfg.shell.len() > 1 {
        cmd.args(&cfg.shell[1..]);
    }
    cmd.arg(cmd_str)
        .current_dir(startup_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return ToolResult {
                output: format!("error: failed to spawn shell '{}': {e}", cfg.shell[0]),
                hint,
                foldable: false,
                numbered: false,
            };
        }
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    const MAX_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
    let out_handle = thread::spawn(move || read_pipe_capped(stdout_pipe, MAX_CAPTURE_BYTES));
    let err_handle = thread::spawn(move || read_pipe_capped(stderr_pipe, MAX_CAPTURE_BYTES));

    let timeout = Duration::from_secs(cfg.timeout_s.max(1));
    let start = Instant::now();
    let mut timed_out = false;
    let mut was_interrupted = false;

    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if interrupted.load(Ordering::Relaxed) {
                    was_interrupted = true;
                    kill_process_tree(&mut child);
                    let _ = child.wait();
                    break -1;
                }
                if start.elapsed() >= timeout {
                    timed_out = true;
                    kill_process_tree(&mut child);
                    let _ = child.wait();
                    break -1;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                kill_process_tree(&mut child);
                break -1;
            }
        }
    };

    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();

    let stdout_str = decode_bytes(&out_bytes);
    let stderr_str = decode_bytes(&err_bytes);

    let mut output = String::with_capacity(stdout_str.len() + stderr_str.len() + 64);
    let _ = writeln!(output, "[exit {exit_code}]");
    if !stdout_str.is_empty() {
        output.push_str(&stdout_str);
        if !output.ends_with('\n') {
            output.push('\n');
        }
    }
    if !stderr_str.is_empty() {
        output.push_str("[stderr]\n");
        output.push_str(&stderr_str);
        if !output.ends_with('\n') {
            output.push('\n');
        }
    }
    if timed_out {
        let _ = writeln!(output, "[timeout after {}s, process killed]", cfg.timeout_s);
    } else if was_interrupted {
        output.push_str("[interrupted]\n");
    }

    ToolResult {
        output,
        hint,
        foldable: true,
        numbered: false,
    }
}

fn read_pipe_capped<R: Read>(pipe: Option<R>, cap: usize) -> Vec<u8> {
    let Some(mut r) = pipe else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match r.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buf.len() < cap {
                    let remain = cap - buf.len();
                    buf.extend_from_slice(&chunk[..n.min(remain)]);
                }
            }
        }
    }
    buf
}

fn kill_process_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
}

fn read_file(args: &Value, startup_dir: &Path) -> ToolResult {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'path'".to_owned(),
            hint: String::new(),
            foldable: false,
            numbered: false,
        };
    };

    let full_path = resolve_path(startup_dir, raw_path);
    let bytes = match fs::read(&full_path) {
        Ok(b) => b,
        Err(e) => {
            return ToolResult {
                output: format!("error reading '{raw_path}': {e}"),
                hint: raw_path.to_owned(),
                foldable: false,
                numbered: false,
            };
        }
    };

    if bytes.iter().take(8192).any(|&b| b == 0) {
        return ToolResult {
            output: format!("[binary file '{raw_path}', {} bytes]", bytes.len()),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    }

    let content = decode_bytes(&bytes);
    if content.is_empty() {
        return ToolResult {
            output: "[empty file]".to_owned(),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: true,
        };
    }

    let mut numbered = String::with_capacity(content.len() + 1024);
    for (idx, line) in content.lines().enumerate() {
        if idx > 0 {
            numbered.push('\n');
        }
        let _ = write!(numbered, "{}: {line}", idx + 1);
    }

    ToolResult {
        output: numbered,
        hint: raw_path.to_owned(),
        foldable: true,
        numbered: true,
    }
}

fn write_file(args: &Value, startup_dir: &Path) -> ToolResult {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'path'".to_owned(),
            hint: String::new(),
            foldable: false,
            numbered: false,
        };
    };
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'content'".to_owned(),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    };

    let full_path = resolve_path(startup_dir, raw_path);
    if let Some(parent) = full_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                return ToolResult {
                    output: format!("error creating directory '{}': {e}", parent.display()),
                    hint: raw_path.to_owned(),
                    foldable: false,
                    numbered: false,
                };
            }
        }
    }

    match fs::write(&full_path, content.as_bytes()) {
        Ok(()) => ToolResult {
            output: format!("ok: wrote {} bytes to '{raw_path}'", content.len()),
            hint: raw_path.to_owned(),
            foldable: true,
            numbered: false,
        },
        Err(e) => ToolResult {
            output: format!("error writing '{raw_path}': {e}"),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        },
    }
}

fn edit_file(args: &Value, startup_dir: &Path) -> ToolResult {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'path'".to_owned(),
            hint: String::new(),
            foldable: false,
            numbered: false,
        };
    };
    let Some(old) = args.get("old").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'old'".to_owned(),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    };
    let Some(new) = args.get("new").and_then(Value::as_str) else {
        return ToolResult {
            output: "error: missing string parameter 'new'".to_owned(),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    };

    if old.is_empty() {
        return ToolResult {
            output: "error: 'old' must not be empty".to_owned(),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    }

    let full_path = resolve_path(startup_dir, raw_path);
    let bytes = match fs::read(&full_path) {
        Ok(b) => b,
        Err(e) => {
            return ToolResult {
                output: format!("error reading '{raw_path}': {e}"),
                hint: raw_path.to_owned(),
                foldable: false,
                numbered: false,
            };
        }
    };
    let content = decode_bytes(&bytes);

    let count = content.matches(old).count();
    let updated = if count == 1 {
        content.replacen(old, new, 1)
    } else if count > 1 {
        return ToolResult {
            output: format!(
                "error: 'old' matched {count} times in '{raw_path}'; provide more surrounding lines to make it unique"
            ),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    } else if content.contains("\r\n") && !old.contains("\r\n") && old.contains('\n') {
        let old_crlf = old.replace('\n', "\r\n");
        let crlf_count = content.matches(&old_crlf).count();
        if crlf_count == 1 {
            let new_crlf = new.replace('\n', "\r\n");
            content.replacen(&old_crlf, &new_crlf, 1)
        } else if crlf_count > 1 {
            return ToolResult {
                output: format!(
                    "error: 'old' matched {crlf_count} times in '{raw_path}'; provide more surrounding lines to make it unique"
                ),
                hint: raw_path.to_owned(),
                foldable: false,
                numbered: false,
            };
        } else {
            return ToolResult {
                output: format!("error: 'old' snippet not found in '{raw_path}'"),
                hint: raw_path.to_owned(),
                foldable: false,
                numbered: false,
            };
        }
    } else {
        return ToolResult {
            output: format!("error: 'old' snippet not found in '{raw_path}'"),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        };
    };

    match fs::write(&full_path, updated.as_bytes()) {
        Ok(()) => ToolResult {
            output: format!("ok: edited '{raw_path}'"),
            hint: raw_path.to_owned(),
            foldable: true,
            numbered: false,
        },
        Err(e) => ToolResult {
            output: format!("error writing '{raw_path}': {e}"),
            hint: raw_path.to_owned(),
            foldable: false,
            numbered: false,
        },
    }
}

fn expand_obs(args: &Value, obs: &ObsStore) -> ToolResult {
    let Some(id_u64) = args.get("id").and_then(Value::as_u64) else {
        return ToolResult {
            output: "error: missing integer parameter 'id'".to_owned(),
            hint: String::new(),
            foldable: false,
            numbered: false,
        };
    };
    let id = id_u64 as u32;
    let Some(entry) = obs.items.get(&id) else {
        return ToolResult {
            output: format!("error: obs#{id} not found (may have been evicted or cleared)"),
            hint: format!("#{id}"),
            foldable: false,
            numbered: false,
        };
    };

    let lines: Vec<&str> = entry.text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return ToolResult {
            output: format!("[obs#{id} empty]"),
            hint: format!("#{id}"),
            foldable: false,
            numbered: false,
        };
    }

    let grep = args.get("grep").and_then(Value::as_str).filter(|s| !s.is_empty());
    let start_1 = args
        .get("start")
        .and_then(Value::as_u64)
        .map_or(1usize, |n| (n as usize).max(1));

    if start_1 > total {
        return ToolResult {
            output: format!("error: start={start_1} exceeds total lines ({total}) in obs#{id}"),
            hint: format!("#{id}"),
            foldable: false,
            numbered: false,
        };
    }

    let default_end = if grep.is_some() {
        total
    } else {
        (start_1 + 199).min(total)
    };
    let end_1 = args
        .get("end")
        .and_then(Value::as_u64)
        .map_or(default_end, |n| (n as usize).clamp(start_1, total));

    const MAX_EXPAND_BYTES: usize = 12 * 1024;
    let mut out = String::new();
    let _ = writeln!(out, "[obs#{id} | lines {start_1}..{end_1} of {total}]");

    let mut matched = 0usize;
    for (idx, &line) in lines.iter().enumerate().take(end_1).skip(start_1 - 1) {
        if let Some(pat) = grep {
            if !line.contains(pat) {
                continue;
            }
        }
        matched += 1;
        if out.len() + line.len() > MAX_EXPAND_BYTES {
            let _ = writeln!(
                out,
                "... [output capped at line {}, call expand_obs(id={id}, start={}, end={end_1}) to continue]",
                idx + 1,
                idx + 1
            );
            break;
        }
        if entry.numbered {
            out.push_str(line);
        } else {
            let _ = write!(out, "{}: {line}", idx + 1);
        }
        out.push('\n');
    }

    if grep.is_some() && matched == 0 {
        out.push_str("(no matching lines)\n");
    }

    ToolResult {
        output: out,
        hint: format!("#{id}"),
        foldable: false,
        numbered: true,
    }
}

fn short_hint(s: &str, max_chars: usize) -> String {
    let first_line = s.lines().next().unwrap_or("").trim();
    for (count, (idx, _)) in first_line.char_indices().enumerate() {
        if count == max_chars {
            return format!("{}...", &first_line[..idx]);
        }
    }
    first_line.to_owned()
}

pub fn decode_bytes(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.to_owned();
    }
    #[cfg(windows)]
    {
        if let Some(s) = decode_gbk_windows(bytes) {
            return s;
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(windows)]
fn decode_gbk_windows(bytes: &[u8]) -> Option<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn MultiByteToWideChar(
            CodePage: u32,
            dwFlags: u32,
            lpMultiByteStr: *const u8,
            cbMultiByte: i32,
            lpWideCharStr: *mut u16,
            cchWideChar: i32,
        ) -> i32;
    }

    const CP_GBK: u32 = 936;
    let Ok(in_len) = i32::try_from(bytes.len()) else {
        return None;
    };
    unsafe {
        let needed = MultiByteToWideChar(CP_GBK, 0, bytes.as_ptr(), in_len, std::ptr::null_mut(), 0);
        if needed <= 0 {
            return None;
        }
        let mut wide = vec![0u16; needed as usize];
        let written = MultiByteToWideChar(
            CP_GBK,
            0,
            bytes.as_ptr(),
            in_len,
            wide.as_mut_ptr(),
            needed,
        );
        if written <= 0 {
            return None;
        }
        wide.truncate(written as usize);
        Some(String::from_utf16_lossy(&wide))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[cfg(windows)]
    fn test_gbk_decoding() {
        // "中文" in GBK (CP936): 0xD6 0xD0 0xCE 0xC4
        let gbk_bytes = [0xD6u8, 0xD0, 0xCE, 0xC4];
        assert_eq!(decode_bytes(&gbk_bytes), "中文");
    }

    #[test]
    fn test_shell_timeout_kills_process() {
        let cfg = ToolsConfig {
            shell: if cfg!(windows) {
                vec![
                    "powershell".into(),
                    "-NoProfile".into(),
                    "-Command".into(),
                ]
            } else {
                vec!["sh".into(), "-c".into()]
            },
            timeout_s: 1,
        };
        let flag = AtomicBool::new(false);
        let cmd = if cfg!(windows) {
            json!({"cmd": "Start-Sleep -Seconds 10"})
        } else {
            json!({"cmd": "sleep 10"})
        };
        let t0 = Instant::now();
        let res = run_shell(&cmd, &cfg, Path::new("."), &flag);
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert!(res.output.contains("timeout after 1s"));
    }
}
