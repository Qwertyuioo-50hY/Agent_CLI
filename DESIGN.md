# Agent CLI 设计方案

## 1. 目标
- Rust 编写,本地终端运行的个人 Agent CLI
- 资源占用低、性能高:二进制约 1–2MB,空闲内存小于 5MB
- 界面只有 `>` 对话提示符,所有配置都写在 `config.json`
- 只支持 OpenAI 兼容接口(`/v1/chat/completions`)

## 2. 架构
```
REPL ─► Agent Loop ─► 组装请求 ─► ureq(HTTPS/SSE) ─► LLM
             ▲                                        │
             └──── 内置工具(Rust 函数) ◄─ tool_call ──┘
```
Agent Loop 的流程:发送请求 → 如果 LLM 返回 tool_call,执行工具,把结果回填后再次请求 → 直到 LLM 给出文本回复,或步数达到 `max_steps`。

## 3. 技术选型
| 项 | 选择 | 理由 |
|---|---|---|
| HTTP | `ureq` + rustls | 同步调用,依赖少;SSE 按行读取即可 |
| 并发 | `std::thread`,不用 tokio | 同一时刻只有一个任务,异步没有收益 |
| JSON | `serde` / `serde_json`(preserve_order) | 能控制请求体字段的顺序 |
| 中断 | `ctrlc` + 原子标志 | Ctrl+C 只中断当前生成,不退出程序 |
| 工具 | 内置函数 | 没有子进程,也不需要 JSON-RPC 开销 |

## 4. 内置工具
| 工具 | 说明 |
|---|---|
| `run_shell(cmd)` | 在启动目录执行命令,返回退出码和输出;超时后杀掉进程 |
| `read_file(path)` | 读取文件,带行号 |
| `write_file(path, content)` | 写入整个文件(新建文件或整体重写) |
| `edit_file(path, old, new)` | 只替换文件中的一段文字,改代码时节省 token |
| `expand_obs(id, start?, end?, grep?)` | 读取被折叠的观察结果片段 |

- 工具的 JSON Schema 在编译期写成常量,调用时用 `match name` 分发
- shell 可配置(`powershell` / `cmd`);命令输出统一转成 UTF-8,兼容 Windows 的 GBK 输出

## 5. 上下文管理
**环形缓冲区**
- 以**回合**为单位(用户需求 + tool_call + 工具结果 + 回复)存放和淘汰,保证 tool_call 与结果始终成对
- 超过 `max_turns` 或 `max_tokens` 任一上限时,淘汰最旧的回合;被淘汰的回合追加写入 `history.jsonl`,之后不再发送给 LLM
- 当前回合在 Agent Loop 进行中不会被淘汰
- `/clear` 命令清空缓冲区

**token 估算**:先用"字符数 ÷ 3"粗估,再用响应中的 `usage.prompt_tokens` 修正估算比例

**观察折叠**
- 工具结果超过 `fold_bytes` 时,全文存入 `ObsStore`,上下文中只保留占位符:
  `[obs#12 read_file main.rs | 3200行 98KB | 已折叠] 头10行…尾5行`
- LLM 需要细节时,调用 `expand_obs` 按需读取

```rust
struct Turn    { msgs: Vec<Message> }
struct Ring    { turns: VecDeque<Turn>, max_turns: usize, max_tokens: usize }
struct ObsStore{ items: HashMap<u32, String>, next: u32 }
```

## 6. 请求拼装顺序(固定)
1. LLM 参数:请求体顶层字段
2. `system`:系统提示 + 工具使用规范
3. `tools`:内置工具 schema
4. 环形缓冲区中的历史回合(从旧到新)
5. 当前需求

1–3 在整个会话中保持不变,能命中服务商的前缀缓存。

## 7. config.json
```json
{
  "llm": {
    "base_url": "https://api.deepseek.com/v1",
    "api_key": "env:DEEPSEEK_API_KEY",
    "model": "deepseek-chat",
    "stream": true,
    "timeout_s": 120,
    "retries": 3,
    "headers": {},
    "params": {
      "temperature": 0.7, "top_p": 1, "max_tokens": 4096,
      "stream_options": { "include_usage": true }
    }
  },
  "prompt": {
    "system": "你是终端助手。",
    "tool_rules": "大输出会折叠为 [obs#id],需要时用 expand_obs 读取。"
  },
  "context": { "max_turns": 6, "max_tokens": 24000, "fold_bytes": 2048 },
  "agent":   { "max_steps": 20, "show_tool_calls": true },
  "tools":   { "shell": ["powershell", "-NoProfile", "-Command"], "timeout_s": 60 }
}
```
- `params` 原样合并进请求体,新增参数不需要改代码;值为 `null` 的项不发送
- `api_key` 支持 `env:` 前缀,从环境变量读取
- 配置文件查找顺序:先找 `./config.json`,再找 `~/.agent/config.json`
- 请求遇到 429/5xx 时按指数退避重试,最多 `retries` 次

## 7.1 交互细节
- 多行输入:行尾 `\` 续行,或用 `"""` 包裹
- 命令:`/clear` 清空缓冲区
- `--debug`:把原始请求和响应写入 `debug.log`

## 8. 目录结构
```
src/
  main.rs     入口
  config.rs   配置加载
  repl.rs     提示符与输出
  llm.rs      请求、SSE 解析、tool_call 分片累积
  agent.rs    Agent Loop
  context.rs  环形缓冲区、折叠、token 预算
  tools.rs    内置工具
```
Release 构建配置:`opt-level="z"`、`lto=true`、`strip=true`、`panic="abort"`、`codegen-units=1`

## 9. 里程碑
- **M1**:配置加载 + REPL + 流式对话
- **M2**:内置工具 + Agent Loop
- **M3**:观察折叠 + `expand_obs`
- **M4**:环形缓冲区 + 写入 history.jsonl + token 预算
