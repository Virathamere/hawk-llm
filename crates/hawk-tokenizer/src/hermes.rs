use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

/// Qwen4 reasoning_effort levels supported natively by Qwen4-35B-A3B and Hermes Agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    #[default]
    High,
    XHigh,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageInput {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallOutput>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| p.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallOutput {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// Format OpenAI chat messages + tool definitions into the Qwen4 / Hermes ChatML prompt format.
pub fn format_qwen4_hermes_prompt(
    messages: &[ChatMessageInput],
    tools: Option<&[ToolDefinition]>,
    reasoning_effort: ReasoningEffort,
) -> String {
    let mut out = String::with_capacity(2048);

    // 1. Build system block, injecting Hermes/Qwen4 XML tool schema when tools are provided
    let mut sys_parts: Vec<String> = Vec::new();
    let mut non_system = Vec::new();
    for msg in messages {
        if msg.role == "system" || msg.role == "developer" {
            if let Some(c) = &msg.content {
                sys_parts.push(c.as_text());
            }
        } else {
            non_system.push(msg);
        }
    }

    let base_sys = if sys_parts.is_empty() {
        "You are a helpful AI assistant.".to_owned()
    } else {
        sys_parts.join("\n\n")
    };

    out.push_str("<|im_start|>system\n");
    out.push_str(&base_sys);

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n");
            out.push_str("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tool_list {
                if let Ok(json) = serde_json::to_string(t) {
                    out.push_str(&json);
                    out.push('\n');
                }
            }
            out.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
    }
    out.push_str("<|im_end|>\n");

    // 2. Conversation turns (user, assistant + prior tool_calls, tool responses)
    for msg in non_system {
        match msg.role.as_str() {
            "tool" => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                if let Some(c) = &msg.content {
                    out.push_str(&c.as_text());
                }
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if let Some(c) = &msg.content {
                    let txt = c.as_text();
                    if !txt.is_empty() {
                        out.push_str(&txt);
                    }
                }
                if let Some(calls) = &msg.tool_calls {
                    for tc in calls {
                        let args_val: Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or(Value::String(tc.function.arguments.clone()));
                        let payload = serde_json::json!({
                            "name": tc.function.name,
                            "arguments": args_val,
                        });
                        out.push_str("\n<tool_call>\n");
                        out.push_str(&payload.to_string());
                        out.push_str("\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            role => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if let Some(c) = &msg.content {
                    out.push_str(&c.as_text());
                }
                out.push_str("<|im_end|>\n");
            }
        }
    }

    // 3. Open assistant generation prefix with Qwen4 reasoning_effort control
    out.push_str("<|im_start|>assistant\n");
    match reasoning_effort {
        ReasoningEffort::Off => {
            out.push_str("<think>\n\n</think>\n");
        }
        ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::XHigh => {
            out.push_str("<think>\n");
        }
    }

    out
}

/// Structured assistant output parsed from raw Qwen4/Hermes model text.
#[derive(Debug, Clone, Default)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallOutput>,
}

/// Parse `<think>...</think>` reasoning blocks and one or more parallel `<tool_call>...</tool_call>` blocks
/// into OpenAI/Hermes structured fields.
pub fn parse_assistant_output(raw: &str, started_inside_think: bool) -> ParsedAssistantOutput {
    let cleaned = raw
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "");
    let mut rest = cleaned.as_str();

    // 1. Extract reasoning content from <think>...</think>
    let mut reasoning_content = None;
    if let Some(end_idx) = rest.find("</think>") {
        let think_part = rest[..end_idx]
            .trim_start_matches("<think>")
            .trim()
            .to_owned();
        if !think_part.is_empty() {
            reasoning_content = Some(think_part);
        }
        rest = &rest[end_idx + "</think>".len()..];
    } else if started_inside_think && rest.starts_with("<think>") {
        // Model emitted unclosed thinking block
        let think_part = rest.trim_start_matches("<think>").trim().to_owned();
        if !think_part.is_empty() {
            reasoning_content = Some(think_part);
        }
        rest = "";
    }

    // 2. Extract all parallel <tool_call>...</tool_call> blocks
    let mut tool_calls = Vec::new();
    let mut visible_content = String::new();
    let mut cursor = rest;

    while let Some(start) = cursor.find("<tool_call>") {
        visible_content.push_str(&cursor[..start]);
        let after_open = &cursor[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            let body = after_open[..end].trim();
            if let Some(tc) = parse_tool_call_json(body) {
                tool_calls.push(tc);
            }
            cursor = &after_open[end + "</tool_call>".len()..];
        } else {
            // Unclosed tag fallback
            if let Some(tc) = parse_tool_call_json(after_open.trim()) {
                tool_calls.push(tc);
            }
            cursor = "";
            break;
        }
    }
    visible_content.push_str(cursor);

    let trimmed_content = visible_content.trim().to_owned();
    let content = if trimmed_content.is_empty() {
        None
    } else {
        Some(trimmed_content)
    };

    ParsedAssistantOutput {
        reasoning_content,
        content,
        tool_calls,
    }
}

fn parse_tool_call_json(body: &str) -> Option<ToolCallOutput> {
    let v: Value = serde_json::from_str(body).ok()?;
    let name = v.get("name")?.as_str()?.to_owned();
    let args = v
        .get("arguments")
        .or_else(|| v.get("parameters"))
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let arguments = match args {
        Value::String(s) => s,
        other => other.to_string(),
    };

    Some(ToolCallOutput {
        id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..16]),
        kind: "function".to_owned(),
        function: ToolCallFunction { name, arguments },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_thinking_and_parallel_hermes_tool_calls() {
        let raw = r#"Let me check the weather and disk usage.</think>
I'll fetch both for you.
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
<tool_call>
{"name": "shell_exec", "arguments": {"cmd": "df -h"}}
</tool_call><|im_end|>"#;

        let parsed = parse_assistant_output(raw, true);
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Let me check the weather and disk usage.")
        );
        assert_eq!(parsed.content.as_deref(), Some("I'll fetch both for you."));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert!(parsed.tool_calls[0].function.arguments.contains("Paris"));
        assert_eq!(parsed.tool_calls[1].function.name, "shell_exec");
        assert!(parsed.tool_calls[0].id.starts_with("call_"));
    }

    #[test]
    fn formats_prompt_with_tools_and_reasoning_off() {
        let msgs = vec![ChatMessageInput {
            role: "user".into(),
            content: Some(MessageContent::Text("What is the weather in Lyon?".into())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let tools = vec![ToolDefinition {
            kind: "function".into(),
            function: FunctionDefinition {
                name: "get_weather".into(),
                description: Some("Get current weather".into()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                })),
            },
        }];

        let prompt = format_qwen4_hermes_prompt(&msgs, Some(&tools), ReasoningEffort::Off);
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
    }
}
