use crate::config::LlmConfig;
use crate::context::{Context, FunctionCall, Message, Ring, ToolCall, Turn};
use crate::tools::TOOLS_SCHEMA_JSON;
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::value::RawValue;
use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ureq::Agent;

pub struct LlmClient {
    agent: OnceLock<Agent>,
    timeout_s: u64,
    endpoint: String,
    tools_raw: Box<RawValue>,
    debug_path: Option<PathBuf>,
}

pub struct LlmOutput {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: Option<usize>,
    pub streamed_text: bool,
    pub interrupted: bool,
}

impl LlmClient {
    pub fn new(cfg: &LlmConfig, debug_path: Option<PathBuf>) -> Result<Self, String> {
        let tools_raw: Box<RawValue> = serde_json::from_str(TOOLS_SCHEMA_JSON)
            .map_err(|e| format!("invalid internal tools schema: {e}"))?;

        Ok(Self {
            agent: OnceLock::new(),
            timeout_s: cfg.timeout_s.max(5),
            endpoint: cfg.endpoint(),
            tools_raw,
            debug_path,
        })
    }

    fn http_agent(&self) -> &Agent {
        self.agent.get_or_init(|| {
            let timeout = self.timeout_s;
            let agent_cfg = Agent::config_builder()
                .http_status_as_error(false)
                .timeout_connect(Some(Duration::from_secs(timeout.min(30))))
                .timeout_send_body(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(timeout)))
                .timeout_per_read(Some(Duration::from_secs(timeout)))
                .build();
            Agent::new_with_config(agent_cfg)
        })
    }

    pub fn tools_schema_chars(&self) -> usize {
        self.tools_raw.get().len()
    }

    pub fn chat(
        &self,
        cfg: &LlmConfig,
        ctx: &Context,
        current_turn: &Turn,
        interrupted: &AtomicBool,
    ) -> Result<LlmOutput, String> {
        let api_key = cfg.resolve_api_key()?;

        let payload = RequestPayload {
            cfg,
            tools_raw: &self.tools_raw,
            ctx,
            current_turn,
        };
        let body_json = serde_json::to_string(&payload)
            .map_err(|e| format!("failed to serialize request: {e}"))?;

        if let Some(dp) = &self.debug_path {
            write_debug(dp, "REQUEST", &body_json);
        }

        let max_attempts = cfg.retries.saturating_add(1);
        let mut last_err = String::new();

        for attempt in 0..max_attempts {
            if interrupted.load(Ordering::Relaxed) {
                return Ok(LlmOutput {
                    content: String::new(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    prompt_tokens: None,
                    streamed_text: false,
                    interrupted: true,
                });
            }

            let mut req = self
                .http_agent()
                .post(&self.endpoint)
                .header("Content-Type", "application/json")
                .header(
                    "Accept",
                    if cfg.stream {
                        "text/event-stream"
                    } else {
                        "application/json"
                    },
                );

            if !api_key.is_empty() {
                req = req.header("Authorization", &format!("Bearer {api_key}"));
            }
            for (k, v) in &cfg.headers {
                req = req.header(k, v);
            }

            match req.send(body_json.as_bytes()) {
                Ok(mut resp) => {
                    let status = resp.status().as_u16();
                    if (200..300).contains(&status) {
                        return if cfg.stream {
                            self.read_sse(resp.into_body().into_reader(), interrupted)
                        } else {
                            let mut raw = String::new();
                            resp.body_mut()
                                .as_reader()
                                .read_to_string(&mut raw)
                                .map_err(|e| format!("failed reading response body: {e}"))?;
                            if let Some(dp) = &self.debug_path {
                                write_debug(dp, "RESPONSE", &raw);
                            }
                            parse_non_stream(&raw)
                        };
                    }

                    let mut err_body = String::new();
                    let _ = resp.body_mut().as_reader().read_to_string(&mut err_body);
                    if let Some(dp) = &self.debug_path {
                        write_debug(dp, &format!("HTTP {status}"), &err_body);
                    }

                    last_err = format!("HTTP {status}: {}", compact_error(&err_body));
                    let retryable = status == 429 || (500..600).contains(&status);
                    if !retryable || attempt + 1 >= max_attempts {
                        return Err(last_err);
                    }
                }
                Err(e) => {
                    last_err = format!("request error: {e}");
                    if let Some(dp) = &self.debug_path {
                        write_debug(dp, "TRANSPORT_ERR", &last_err);
                    }
                    if attempt + 1 >= max_attempts {
                        return Err(last_err);
                    }
                }
            }

            let backoff_ms = 1000u64 << attempt.min(4);
            if !sleep_interruptible(backoff_ms, interrupted) {
                return Ok(LlmOutput {
                    content: String::new(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    prompt_tokens: None,
                    streamed_text: false,
                    interrupted: true,
                });
            }
        }

        Err(last_err)
    }

    fn read_sse<R: Read>(
        &self,
        reader: R,
        interrupted: &AtomicBool,
    ) -> Result<LlmOutput, String> {
        let mut buf_reader = BufReader::new(reader);
        let mut line = String::with_capacity(512);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut acc_calls: Vec<ToolCallAcc> = Vec::new();
        let mut prompt_tokens: Option<usize> = None;
        let mut streamed_text = false;
        let mut was_interrupted = false;
        let mut debug_buf = if self.debug_path.is_some() {
            Some(String::new())
        } else {
            None
        };

        let mut stdout = io::stdout();

        loop {
            if interrupted.load(Ordering::Relaxed) {
                was_interrupted = true;
                break;
            }

            line.clear();
            match buf_reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) => {
                    if interrupted.load(Ordering::Relaxed) {
                        was_interrupted = true;
                        break;
                    }
                    if let Some(db) = &debug_buf {
                        if let Some(dp) = &self.debug_path {
                            write_debug(dp, "SSE_STREAM_PARTIAL", db);
                        }
                    }
                    return Err(format!("SSE stream read error: {e}"));
                }
            }

            if let Some(db) = &mut debug_buf {
                db.push_str(&line);
            }

            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            let Some(rest) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data = rest.trim_start();
            if data == "[DONE]" {
                // Drain trailing newline so ureq returns keep-alive socket to pool.
                let mut sink = [0u8; 64];
                while let Ok(n) = buf_reader.read(&mut sink) {
                    if n == 0 {
                        break;
                    }
                }
                break;
            }

            let chunk: StreamChunk = match serde_json::from_str(data) {
                Ok(c) => c,
                Err(_) => continue,
            };

            if let Some(u) = chunk.usage {
                if u.prompt_tokens > 0 {
                    prompt_tokens = Some(u.prompt_tokens);
                }
            }

            if let Some(choice) = chunk.choices.into_iter().next() {
                if let Some(rc) = choice.delta.reasoning_content {
                    if !rc.is_empty() {
                        reasoning.push_str(&rc);
                    }
                }
                if let Some(txt) = choice.delta.content {
                    if !txt.is_empty() {
                        let _ = stdout.write_all(txt.as_bytes());
                        let _ = stdout.flush();
                        content.push_str(&txt);
                        streamed_text = true;
                    }
                }
                if let Some(tcs) = choice.delta.tool_calls {
                    for tc in tcs {
                        let idx = tc.index.unwrap_or(0);
                        if acc_calls.len() <= idx {
                            acc_calls.resize_with(idx + 1, ToolCallAcc::default);
                        }
                        let slot = &mut acc_calls[idx];
                        if let Some(id) = tc.id {
                            if !id.is_empty() && slot.id.is_empty() {
                                slot.id = id;
                            }
                        }
                        if let Some(f) = tc.function {
                            if let Some(name) = f.name {
                                if !name.is_empty() {
                                    slot.name.push_str(&name);
                                }
                            }
                            if let Some(args) = f.arguments {
                                slot.arguments.push_str(&args);
                            }
                        }
                    }
                }
            }
        }

        if let Some(db) = &debug_buf {
            if let Some(dp) = &self.debug_path {
                write_debug(dp, "SSE_STREAM", db);
            }
        }

        let tool_calls = if was_interrupted {
            Vec::new()
        } else {
            acc_calls
                .into_iter()
                .enumerate()
                .filter(|(_, c)| !c.name.is_empty())
                .map(|(i, c)| ToolCall {
                    id: if c.id.is_empty() {
                        format!("call_{i}")
                    } else {
                        c.id
                    },
                    call_type: Cow::Borrowed("function"),
                    function: FunctionCall {
                        name: c.name,
                        arguments: c.arguments,
                    },
                })
                .collect()
        };

        Ok(LlmOutput {
            content,
            reasoning: if reasoning.is_empty() {
                None
            } else {
                Some(reasoning)
            },
            tool_calls,
            prompt_tokens,
            streamed_text,
            interrupted: was_interrupted,
        })
    }
}

struct RequestPayload<'a> {
    cfg: &'a LlmConfig,
    tools_raw: &'a RawValue,
    ctx: &'a Context,
    current_turn: &'a Turn,
}

impl Serialize for RequestPayload<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        // 1. LLM top-level parameters first
        map.serialize_entry("model", &self.cfg.model)?;
        map.serialize_entry("stream", &self.cfg.stream)?;
        for (k, v) in &self.cfg.params {
            if v.is_null() {
                continue;
            }
            if matches!(k.as_str(), "model" | "stream" | "tools" | "messages") {
                continue;
            }
            if !self.cfg.stream && k == "stream_options" {
                continue;
            }
            map.serialize_entry(k, v)?;
        }
        // 2 & 3. Static tools schema + messages (system -> ring history -> current turn)
        map.serialize_entry("tools", self.tools_raw)?;
        map.serialize_entry(
            "messages",
            &MessagesSeq {
                system: self.ctx.system_msg.as_ref(),
                ring: &self.ctx.ring,
                current: self.current_turn,
            },
        )?;
        map.end()
    }
}

struct MessagesSeq<'a> {
    system: Option<&'a Message>,
    ring: &'a Ring,
    current: &'a Turn,
}

impl Serialize for MessagesSeq<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let ring_count: usize = self.ring.turns.iter().map(|t| t.msgs.len()).sum();
        let total = usize::from(self.system.is_some()) + ring_count + self.current.msgs.len();
        let mut seq = serializer.serialize_seq(Some(total))?;
        if let Some(sys) = self.system {
            seq.serialize_element(sys)?;
        }
        for turn in &self.ring.turns {
            for msg in &turn.msgs {
                seq.serialize_element(msg)?;
            }
        }
        for msg in &self.current.msgs {
            seq.serialize_element(msg)?;
        }
        seq.end()
    }
}

#[derive(Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Deserialize)]
struct StreamToolCall {
    index: Option<usize>,
    id: Option<String>,
    function: Option<StreamFunction>,
}

#[derive(Deserialize)]
struct StreamFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default)]
    prompt_tokens: usize,
}

#[derive(Deserialize)]
struct NonStreamResponse {
    #[serde(default)]
    choices: Vec<NonStreamChoice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct NonStreamChoice {
    message: NonStreamMessage,
}

#[derive(Deserialize)]
struct NonStreamMessage {
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

fn parse_non_stream(raw: &str) -> Result<LlmOutput, String> {
    let parsed: NonStreamResponse =
        serde_json::from_str(raw).map_err(|e| format!("invalid response JSON: {e}"))?;
    let prompt_tokens = parsed.usage.and_then(|u| {
        if u.prompt_tokens > 0 {
            Some(u.prompt_tokens)
        } else {
            None
        }
    });
    let Some(choice) = parsed.choices.into_iter().next() else {
        return Err("response contained no choices".to_owned());
    };
    let content = choice.message.content.unwrap_or_default();
    let mut streamed_text = false;
    if !content.is_empty() {
        print!("{content}");
        let _ = io::stdout().flush();
        streamed_text = true;
    }
    Ok(LlmOutput {
        content,
        reasoning: choice.message.reasoning_content,
        tool_calls: choice.message.tool_calls.unwrap_or_default(),
        prompt_tokens,
        streamed_text,
        interrupted: false,
    })
}

fn compact_error(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(msg) = v
            .get("error")
            .and_then(|e| e.get("message").or(Some(e)))
            .and_then(|m| m.as_str())
        {
            return msg.to_owned();
        }
    }
    let trimmed = body.trim();
    if trimmed.len() > 300 {
        let mut end = 300;
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &trimmed[..end])
    } else {
        trimmed.to_owned()
    }
}

fn sleep_interruptible(total_ms: u64, interrupted: &AtomicBool) -> bool {
    let mut elapsed = 0u64;
    while elapsed < total_ms {
        if interrupted.load(Ordering::Relaxed) {
            return false;
        }
        let step = (total_ms - elapsed).min(50);
        thread::sleep(Duration::from_millis(step));
        elapsed += step;
    }
    true
}

fn write_debug(path: &PathBuf, tag: &str, body: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "=== [{ts}] {tag} ===\n{body}\n");
    }
}
