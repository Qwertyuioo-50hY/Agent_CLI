use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct Config {
    pub llm: LlmConfig,
    #[serde(default)]
    pub prompt: PromptConfig,
    #[serde(default)]
    pub context: ContextConfig,
    #[serde(default)]
    pub agent: AgentConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
}

#[derive(Debug, Deserialize)]
pub struct LlmConfig {
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    pub model: String,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default = "default_llm_timeout")]
    pub timeout_s: u64,
    #[serde(default = "default_retries")]
    pub retries: u32,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub params: Map<String, Value>,
}

impl LlmConfig {
    pub fn resolve_api_key(&self) -> Result<String, String> {
        let raw = self.api_key.trim();
        if let Some(var) = raw.strip_prefix("env:") {
            std::env::var(var.trim())
                .map_err(|_| format!("environment variable '{}' is not set", var.trim()))
        } else {
            Ok(raw.to_owned())
        }
    }

    pub fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_owned()
        } else {
            format!("{base}/chat/completions")
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct PromptConfig {
    #[serde(default = "default_system_prompt")]
    pub system: String,
    #[serde(default = "default_tool_rules")]
    pub tool_rules: String,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self {
            system: default_system_prompt(),
            tool_rules: default_tool_rules(),
        }
    }
}

impl PromptConfig {
    pub fn combined_system(&self) -> String {
        match (self.system.trim(), self.tool_rules.trim()) {
            ("", "") => String::new(),
            (s, "") => s.to_owned(),
            ("", r) => r.to_owned(),
            (s, r) => format!("{s}\n\n{r}"),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ContextConfig {
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_fold_bytes")]
    pub fold_bytes: usize,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_turns: default_max_turns(),
            max_tokens: default_max_tokens(),
            fold_bytes: default_fold_bytes(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct AgentConfig {
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default = "default_true")]
    pub show_tool_calls: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps: default_max_steps(),
            show_tool_calls: true,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ToolsConfig {
    #[serde(default = "default_shell")]
    pub shell: Vec<String>,
    #[serde(default = "default_tool_timeout")]
    pub timeout_s: u64,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            shell: default_shell(),
            timeout_s: default_tool_timeout(),
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_llm_timeout() -> u64 {
    120
}
fn default_retries() -> u32 {
    3
}
fn default_system_prompt() -> String {
    "你是终端助手。".to_owned()
}
fn default_tool_rules() -> String {
    "大输出会折叠为 [obs#id],需要时用 expand_obs 读取。修改已有文件优先用 edit_file。".to_owned()
}
fn default_max_turns() -> usize {
    6
}
fn default_max_tokens() -> usize {
    24000
}
fn default_fold_bytes() -> usize {
    2048
}
fn default_max_steps() -> usize {
    20
}
fn default_tool_timeout() -> u64 {
    60
}
fn default_shell() -> Vec<String> {
    if cfg!(windows) {
        vec![
            "powershell".to_owned(),
            "-NoProfile".to_owned(),
            "-Command".to_owned(),
        ]
    } else {
        vec!["sh".to_owned(), "-c".to_owned()]
    }
}

impl Config {
    pub fn load(explicit: Option<&Path>) -> Result<Self, String> {
        let path = Self::find_path(explicit)?;
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
        if cfg.tools.shell.is_empty() {
            return Err("tools.shell must not be empty".to_owned());
        }
        Ok(cfg)
    }

    fn find_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(p) = explicit {
            return if p.is_file() {
                Ok(p.to_path_buf())
            } else {
                Err(format!("config file not found: {}", p.display()))
            };
        }

        let local = PathBuf::from("config.json");
        if local.is_file() {
            return Ok(local);
        }

        if let Some(home) = home_dir() {
            let global = home.join(".agent").join("config.json");
            if global.is_file() {
                return Ok(global);
            }
        }

        Err("config.json not found in ./config.json or ~/.agent/config.json".to_owned())
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}
