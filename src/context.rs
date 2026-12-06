use crate::config::{ContextConfig, PromptConfig};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: Cow<'static, str>,
    pub function: FunctionCall,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Cow<'static, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(text: String) -> Self {
        Self {
            role: Cow::Borrowed("system"),
            content: Some(text),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(text: String) -> Self {
        Self {
            role: Cow::Borrowed("user"),
            content: Some(text),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(text: String, reasoning: Option<String>) -> Self {
        Self {
            role: Cow::Borrowed("assistant"),
            content: Some(text),
            reasoning_content: reasoning.filter(|s| !s.is_empty()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant_tool_calls(
        text: String,
        reasoning: Option<String>,
        calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: Cow::Borrowed("assistant"),
            content: if text.is_empty() { None } else { Some(text) },
            reasoning_content: reasoning.filter(|s| !s.is_empty()),
            tool_calls: Some(calls),
            tool_call_id: None,
        }
    }

    pub fn tool(tool_call_id: String, content: String) -> Self {
        Self {
            role: Cow::Borrowed("tool"),
            content: Some(content),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id),
        }
    }

    pub fn char_len(&self) -> usize {
        let mut n = 12;
        if let Some(c) = &self.content {
            n += c.chars().count();
        }
        if let Some(r) = &self.reasoning_content {
            n += r.chars().count();
        }
        if let Some(calls) = &self.tool_calls {
            for tc in calls {
                n += tc.id.len() + tc.function.name.len() + tc.function.arguments.chars().count() + 16;
            }
        }
        n
    }
}

pub struct Turn {
    pub msgs: Vec<Message>,
    pub obs_ids: Vec<u32>,
}

impl Turn {
    pub fn new_user(input: String) -> Self {
        Self {
            msgs: vec![Message::user(input)],
            obs_ids: Vec::new(),
        }
    }

    pub fn char_len(&self) -> usize {
        self.msgs.iter().map(Message::char_len).sum()
    }
}

pub struct Ring {
    pub turns: VecDeque<Turn>,
    pub max_turns: usize,
    pub max_tokens: usize,
}

pub struct ObsEntry {
    pub text: String,
    pub numbered: bool,
}

pub struct ObsStore {
    pub items: HashMap<u32, ObsEntry>,
    pub next: u32,
}

impl ObsStore {
    pub fn new() -> Self {
        Self {
            items: HashMap::new(),
            next: 1,
        }
    }

    pub fn insert(&mut self, text: String, numbered: bool) -> u32 {
        let id = self.next;
        self.next = self.next.wrapping_add(1).max(1);
        self.items.insert(id, ObsEntry { text, numbered });
        id
    }

    pub fn remove(&mut self, id: u32) {
        self.items.remove(&id);
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.next = 1;
    }
}

pub struct Context {
    pub system_msg: Option<Message>,
    pub ring: Ring,
    pub obs: ObsStore,
    pub fold_bytes: usize,
    chars_per_token: f64,
    base_chars: usize,
    history_path: PathBuf,
}

impl Context {
    pub fn new(
        prompt_cfg: &PromptConfig,
        ctx_cfg: &ContextConfig,
        tools_schema_chars: usize,
        history_path: PathBuf,
    ) -> Self {
        let sys_text = prompt_cfg.combined_system();
        let system_msg = if sys_text.is_empty() {
            None
        } else {
            Some(Message::system(sys_text))
        };
        let sys_chars = system_msg.as_ref().map_or(0, Message::char_len);
        Self {
            system_msg,
            ring: Ring {
                turns: VecDeque::with_capacity(ctx_cfg.max_turns.saturating_add(1)),
                max_turns: ctx_cfg.max_turns,
                max_tokens: ctx_cfg.max_tokens,
            },
            obs: ObsStore::new(),
            fold_bytes: ctx_cfg.fold_bytes,
            chars_per_token: 3.0,
            base_chars: sys_chars + tools_schema_chars,
            history_path,
        }
    }

    pub fn clear(&mut self) {
        self.ring.turns.clear();
        self.obs.clear();
    }

    pub fn calibrate_usage(&mut self, prompt_chars: usize, prompt_tokens: usize) {
        if prompt_chars > 0 && prompt_tokens > 0 {
            let observed = (prompt_chars as f64 / prompt_tokens as f64).clamp(0.5, 10.0);
            self.chars_per_token = 0.3 * self.chars_per_token + 0.7 * observed;
        }
    }

    pub fn trim_for_request(&mut self, current_turn: &Turn) -> usize {
        while self.ring.turns.len() > self.ring.max_turns {
            if let Some(evicted) = self.ring.turns.pop_front() {
                self.evict_turn(evicted);
            }
        }

        let cur_chars = current_turn.char_len();
        loop {
            let ring_chars: usize = self.ring.turns.iter().map(Turn::char_len).sum();
            let total_chars = self.base_chars + ring_chars + cur_chars;
            let est_tokens = (total_chars as f64 / self.chars_per_token) as usize;
            if self.ring.turns.is_empty() || est_tokens <= self.ring.max_tokens {
                return total_chars;
            }
            if let Some(evicted) = self.ring.turns.pop_front() {
                self.evict_turn(evicted);
            }
        }
    }

    pub fn finish_turn(&mut self, mut turn: Turn) {
        for msg in &mut turn.msgs {
            msg.reasoning_content = None;
        }
        self.ring.turns.push_back(turn);
        while self.ring.turns.len() > self.ring.max_turns {
            if let Some(evicted) = self.ring.turns.pop_front() {
                self.evict_turn(evicted);
            }
        }
    }

    pub fn fold_if_needed(
        &mut self,
        tool_name: &str,
        hint: &str,
        output: String,
        numbered: bool,
        current_turn: &mut Turn,
    ) -> String {
        if self.fold_bytes == 0 || output.len() <= self.fold_bytes {
            return output;
        }

        let byte_len = output.len();
        let size_str = if byte_len >= 1024 {
            format!("{}KB", (byte_len + 512) / 1024)
        } else {
            format!("{byte_len}B")
        };

        let preview = build_preview(&output);
        let line_count = output.lines().count().max(1);
        let id = self.obs.insert(output, numbered);
        current_turn.obs_ids.push(id);

        let label = if hint.is_empty() {
            tool_name.to_owned()
        } else {
            format!("{tool_name} {hint}")
        };

        format!(
            "[obs#{id} {label} | {line_count}行 {size_str} | 已折叠]\n{preview}\n(需要细节时调用 expand_obs(id={id}, start=1, end=100))"
        )
    }

    fn evict_turn(&mut self, turn: Turn) {
        for id in &turn.obs_ids {
            self.obs.remove(*id);
        }
        #[derive(Serialize)]
        struct HistoryRecord<'a> {
            ts: u64,
            messages: &'a [Message],
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let rec = HistoryRecord {
            ts,
            messages: &turn.msgs,
        };
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.history_path)
        {
            if let Ok(line) = serde_json::to_string(&rec) {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

fn truncate_line(s: &str, max_chars: usize) -> String {
    let mut end_idx = s.len();
    for (count, (idx, _)) in s.char_indices().enumerate() {
        if count == max_chars {
            end_idx = idx;
            return format!("{}...", &s[..end_idx]);
        }
    }
    let _ = end_idx;
    s.to_owned()
}

fn build_preview(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let mut out = String::new();
    if total <= 15 {
        for (i, line) in lines.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&truncate_line(line, 200));
        }
    } else {
        for (i, line) in lines[..10].iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&truncate_line(line, 200));
        }
        out.push_str(&format!("\n... (省略 {} 行) ...\n", total - 15));
        for (i, line) in lines[total - 5..].iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&truncate_line(line, 200));
        }
    }
    out
}
