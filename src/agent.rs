use crate::config::Config;
use crate::context::{Context, Message, Turn};
use crate::llm::LlmClient;
use crate::tools;
use serde_json::Value;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn run_turn(
    user_input: String,
    cfg: &Config,
    llm: &LlmClient,
    ctx: &mut Context,
    startup_dir: &Path,
    interrupted: &AtomicBool,
) {
    interrupted.store(false, Ordering::SeqCst);
    let mut current_turn = Turn::new_user(user_input);
    let max_steps = cfg.agent.max_steps.max(1);

    for step in 0..max_steps {
        if interrupted.load(Ordering::Relaxed) {
            finalize_interrupted(ctx, current_turn);
            return;
        }

        let prompt_chars = ctx.trim_for_request(&current_turn);
        let out = match llm.chat(&cfg.llm, ctx, &current_turn, interrupted) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("\n[error] {e}");
                finalize_after_abort(ctx, current_turn);
                return;
            }
        };

        if let Some(pt) = out.prompt_tokens {
            ctx.calibrate_usage(prompt_chars, pt);
        }

        if out.interrupted {
            if out.streamed_text && !out.content.ends_with('\n') {
                println!();
            }
            println!("[interrupted]");
            if !out.content.is_empty() {
                current_turn
                    .msgs
                    .push(Message::assistant(out.content, out.reasoning));
                ctx.finish_turn(current_turn);
            } else {
                finalize_interrupted(ctx, current_turn);
            }
            return;
        }

        if out.tool_calls.is_empty() {
            if out.streamed_text && !out.content.ends_with('\n') {
                println!();
            }
            current_turn
                .msgs
                .push(Message::assistant(out.content, out.reasoning));
            ctx.finish_turn(current_turn);
            return;
        }

        if out.streamed_text && !out.content.ends_with('\n') {
            println!();
        }

        let calls = out.tool_calls;
        current_turn.msgs.push(Message::assistant_tool_calls(
            out.content,
            out.reasoning,
            calls.clone(),
        ));

        for tc in calls {
            if interrupted.load(Ordering::Relaxed) {
                current_turn
                    .msgs
                    .push(Message::tool(tc.id, "[interrupted]".to_owned()));
                continue;
            }

            if cfg.agent.show_tool_calls {
                println!(
                    "[tool] {}({})",
                    tc.function.name,
                    compact_args(&tc.function.arguments, 96)
                );
                let _ = io::stdout().flush();
            }

            let parsed_args: Value = match serde_json::from_str(&tc.function.arguments) {
                Ok(v) => v,
                Err(e) => {
                    current_turn.msgs.push(Message::tool(
                        tc.id,
                        format!("error: invalid JSON tool arguments: {e}"),
                    ));
                    continue;
                }
            };

            let res = tools::execute(
                &tc.function.name,
                &parsed_args,
                &cfg.tools,
                startup_dir,
                &ctx.obs,
                interrupted,
            );

            let final_output = if res.foldable {
                ctx.fold_if_needed(
                    &tc.function.name,
                    &res.hint,
                    res.output,
                    res.numbered,
                    &mut current_turn,
                )
            } else {
                res.output
            };

            current_turn.msgs.push(Message::tool(tc.id, final_output));
        }

        if step + 1 == max_steps {
            println!("[stopped: max_steps ({max_steps}) reached]");
            current_turn.msgs.push(Message::assistant(
                format!("[stopped: max_steps ({max_steps}) reached]"),
                None,
            ));
            ctx.finish_turn(current_turn);
            return;
        }
    }
}

fn finalize_interrupted(ctx: &mut Context, mut turn: Turn) {
    println!("[interrupted]");
    if turn.msgs.len() > 1 {
        turn.msgs
            .push(Message::assistant("[interrupted]".to_owned(), None));
        ctx.finish_turn(turn);
    }
}

fn finalize_after_abort(ctx: &mut Context, mut turn: Turn) {
    if turn.msgs.len() > 1 {
        turn.msgs
            .push(Message::assistant("[aborted due to error]".to_owned(), None));
        ctx.finish_turn(turn);
    }
}

fn compact_args(raw: &str, max_chars: usize) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    for (count, (idx, _)) in trimmed.char_indices().enumerate() {
        if count == max_chars {
            return format!("{}...", &trimmed[..idx]);
        }
    }
    trimmed.to_owned()
}
