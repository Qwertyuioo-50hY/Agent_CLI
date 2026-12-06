mod agent;
mod config;
mod context;
mod llm;
mod repl;
mod tools;

use config::Config;
use context::Context;
use llm::LlmClient;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn main() {
    init_console_utf8();

    let mut debug = false;
    let mut config_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--debug" => debug = true,
            "--config" | "-c" => {
                let Some(p) = args.next() else {
                    eprintln!("error: --config requires a file path");
                    process::exit(1);
                };
                config_path = Some(PathBuf::from(p));
            }
            "--help" | "-h" => {
                println!("Usage: agent-cli [--config <path>] [--debug]");
                return;
            }
            "--version" | "-V" => {
                println!("agent-cli {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                process::exit(1);
            }
        }
    }

    let startup_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let cfg = match Config::load(config_path.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };

    let debug_path = if debug {
        Some(startup_dir.join("debug.log"))
    } else {
        None
    };

    let llm = match LlmClient::new(&cfg.llm, debug_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };

    let mut ctx = Context::new(
        &cfg.prompt,
        &cfg.context,
        llm.tools_schema_chars(),
        startup_dir.join("history.jsonl"),
    );

    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let flag = Arc::clone(&interrupted);
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
    }

    repl::run(&cfg, &llm, &mut ctx, &startup_dir, &interrupted);
}

fn init_console_utf8() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleOutputCP(wCodePageID: u32) -> i32;
            fn SetConsoleCP(wCodePageID: u32) -> i32;
        }
        const CP_UTF8: u32 = 65001;
        unsafe {
            let _ = SetConsoleOutputCP(CP_UTF8);
            let _ = SetConsoleCP(CP_UTF8);
        }
    }
}
