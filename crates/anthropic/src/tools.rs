use super::{Block, Delta, PROVIDER};
use inference_keel_core::{Error, FunctionCall, FunctionTool};
use inference_keel_http::{MAX_FUNCTION_ARGUMENT_BYTES, MAX_FUNCTION_CALLS};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

const FAILED: Error = Error::StreamFailed(PROVIDER);

pub(super) fn definitions(tools: &[FunctionTool]) -> Result<Vec<Value>, Error> {
    Ok(tools
        .iter()
        .zip(inference_keel_http::function_schemas(tools)?)
        .map(|(tool, parameters)| {
            json!({"name":tool.name, "description":tool.description,
            "input_schema":parameters, "strict":tool.strict})
        })
        .collect())
}

enum Content {
    Text,
    Other,
    Tool(FunctionCall),
}

struct Pending {
    content: Content,
    closed: bool,
    /// The arguments ended as invalid JSON. The answer may have reached the output limit inside
    /// them, and only the stop reason, which comes later, tells that apart from a broken stream.
    malformed: bool,
}

pub(super) struct Blocks {
    allowed: HashSet<String>,
    ids: HashSet<String>,
    pending: BTreeMap<u64, Pending>,
}

impl Blocks {
    pub fn new(tools: &[FunctionTool]) -> Self {
        Self {
            allowed: tools.iter().map(|tool| tool.name.clone()).collect(),
            ids: HashSet::new(),
            pending: BTreeMap::new(),
        }
    }

    pub fn start(&mut self, index: Option<u64>, block: &Block) -> Result<(), Error> {
        let index = index.ok_or(FAILED)?;
        if self.pending.contains_key(&index) || self.pending.len() >= 1024 {
            return Err(FAILED);
        }
        let content = match block {
            Block::Text { .. } => Content::Text,
            Block::Other => Content::Other,
            Block::ToolUse { id, name, input } => {
                if id.is_empty()
                    || !self.allowed.contains(name)
                    || self.ids.len() >= MAX_FUNCTION_CALLS
                    || !self.ids.insert(id.clone())
                    || !input.as_object().is_some_and(|object| object.is_empty())
                {
                    return Err(FAILED);
                }
                // Anthropic has one identifier, used both as content item ID and result correlation.
                Content::Tool(FunctionCall {
                    item_id: id.clone(),
                    call_id: id.clone(),
                    name: name.clone(),
                    arguments_json: String::new(),
                })
            }
        };
        self.pending.insert(
            index,
            Pending {
                content,
                closed: false,
                malformed: false,
            },
        );
        Ok(())
    }

    pub fn delta(&mut self, index: Option<u64>, delta: &Delta) -> Result<(), Error> {
        let pending = self.pending.get_mut(&index.ok_or(FAILED)?).ok_or(FAILED)?;
        if pending.closed {
            return Err(FAILED);
        }
        match (&mut pending.content, delta) {
            (Content::Text, Delta::Text { .. }) | (Content::Other, Delta::Other) => Ok(()),
            (Content::Tool(call), Delta::InputJson { partial_json }) => {
                if call.arguments_json.len().saturating_add(partial_json.len())
                    > MAX_FUNCTION_ARGUMENT_BYTES
                {
                    return Err(FAILED);
                }
                call.arguments_json.push_str(partial_json);
                Ok(())
            }
            _ => Err(FAILED),
        }
    }

    pub fn stop(&mut self, index: Option<u64>) -> Result<(), Error> {
        let pending = self.pending.get_mut(&index.ok_or(FAILED)?).ok_or(FAILED)?;
        if pending.closed {
            return Err(FAILED);
        }
        if let Content::Tool(call) = &mut pending.content {
            // A tool without arguments streams no JSON text at all, or only empty
            // `partial_json` fragments; its `content_block_start` already carried
            // `input: {}`, which `start` requires.
            if call.arguments_json.trim().is_empty() {
                call.arguments_json = "{}".to_owned();
            } else {
                pending.malformed = !serde_json::from_str::<Value>(&call.arguments_json)
                    .is_ok_and(|value| value.is_object());
            }
        }
        pending.closed = true;
        Ok(())
    }

    pub fn finish(self, reason: Option<&str>) -> Result<Vec<FunctionCall>, Error> {
        if self.pending.values().any(|p| !p.closed || p.malformed) {
            return Err(FAILED);
        }
        match (reason, self.ids.is_empty()) {
            (Some("tool_use"), false) | (Some("end_turn" | "stop_sequence"), true) => {}
            _ => return Err(FAILED),
        }
        Ok(self
            .pending
            .into_values()
            .filter_map(|pending| match pending.content {
                Content::Tool(call) => Some(call),
                _ => None,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use inference_keel_core::{StreamEvent, TokenUsage, ToolRequest};
    use inference_keel_test_support::{Exchange, run};

    fn definition() -> FunctionTool {
        FunctionTool {
            name: "find".into(),
            description: "Find value".into(),
            parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}}}"#.into(),
            strict: true,
        }
    }

    fn start(index: u64, id: &str) -> Value {
        json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":id,"name":"find","input":{}}})
    }

    fn delta(index: u64, part: &str) -> Value {
        json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":part}})
    }

    fn close(index: u64) -> Value {
        json!({"type":"content_block_stop","index":index})
    }

    fn terminal(reason: &str) -> Vec<Value> {
        vec![
            json!({"type":"message_delta","delta":{"stop_reason":reason},"usage":{"output_tokens":4}}),
            json!({"type":"message_stop"}),
        ]
    }

    async fn fixture(events: Vec<Value>) -> Vec<Result<StreamEvent, Error>> {
        let payload = std::iter::once(json!({"type":"message_start","message":{"usage":{"input_tokens":5,"cache_read_input_tokens":2}}}))
            .chain(events).map(|item|format!("data: {item}\n\n")).collect::<String>();
        let exchange = Exchange::new("POST /v1/messages HTTP/1.1", "text/event-stream",payload)
            .header("x-api-key","synthetic-key")
            .header("anthropic-version","2026-10-21")
            .header("accept","text/event-stream")
            .json_fields(json!({
                "model":"fixture","messages":[{"role":"user","content":"prompt"}],"max_tokens":1024,
                "stream":true,"tools":[{"name":"find","description":"Find value","input_schema":{"type":"object","properties":{"q":{"type":"string"}}},"strict":true}]
            }));
        run(vec![exchange], |client, base| async move {
            crate::stream_with_tools(
                &client,
                &format!("{base}/v1/messages"),
                "synthetic-key",
                ToolRequest {
                    model: "fixture",
                    prompt: "prompt",
                    tools: &[definition()],
                },
                None,
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
        })
        .await
    }

    #[tokio::test]
    async fn fragmented_interleaved_tools_and_text_preserve_ids_and_final_usage() {
        let mut events = vec![
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Working"}}),
            close(0),
            start(1, "tool_a"),
            start(2, "tool_b"),
            delta(1, r#"{"q":"#),
            delta(2, "{}"),
            close(2),
            delta(1, r#""🦀"}"#),
            close(1),
        ];
        events.extend(terminal("tool_use"));
        let calls = [("tool_a", r#"{"q":"🦀"}"#), ("tool_b", "{}")]
            .into_iter()
            .map(|(id, args)| {
                Ok(StreamEvent::ToolCall(FunctionCall {
                    call_id: id.into(),
                    item_id: id.into(),
                    name: "find".into(),
                    arguments_json: args.into(),
                }))
            });
        let expected = std::iter::once(Ok(StreamEvent::TextDelta("Working".into())))
            .chain(calls)
            .chain([Ok(StreamEvent::Usage(TokenUsage {
                input_tokens: Some(7),
                output_tokens: Some(4),
            }))])
            .collect::<Vec<_>>();
        assert_eq!(fixture(events).await, expected);
    }

    #[tokio::test]
    async fn closed_calls_are_not_proposed_without_successful_terminal_handoff() {
        let complete = vec![start(0, "tool_a"), delta(0, "{}"), close(0)];
        let cases = [
            vec![],
            vec![json!({"type":"error"})],
            terminal("end_turn"),
            terminal("schema_enforcement_failed"),
        ];
        for suffix in cases {
            let mut events = complete.clone();
            events.extend(suffix);
            assert_eq!(fixture(events).await, [Err(FAILED)]);
        }
        for mut events in [
            vec![start(0, "tool_a"), delta(0, "{}")],
            vec![start(0, "tool_a"), delta(0, "{"), close(0)],
            vec![start(0, "tool_a"), delta(0, "[]"), close(0)],
            vec![start(0, "tool_a"), start(0, "tool_b")],
            vec![start(0, "tool_a"), start(1, "tool_a")],
            vec![start(0, "tool_a"), delta(1, "{}")],
            vec![start(0, "tool_a"), delta(0, "{}"), close(0), delta(0, "{}")],
            vec![
                start(0, "tool_a"),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"wrong"}}),
            ],
            vec![
                json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tool_x","name":"unknown","input":{}}}),
            ],
            vec![],
        ] {
            events.extend(terminal("tool_use"));
            assert_eq!(fixture(events).await, [Err(FAILED)]);
        }
    }

    #[tokio::test]
    async fn answer_that_reaches_the_limit_never_proposes_its_calls() {
        for calls in [
            // Cut inside the arguments, with and without the end of the block.
            vec![start(0, "tool_a"), delta(0, r#"{"q":"va"#), close(0)],
            vec![start(0, "tool_a"), delta(0, r#"{"q":"va"#)],
            // Cut after a complete call: the answer may have had more of them.
            vec![start(0, "tool_a"), delta(0, "{}"), close(0)],
        ] {
            let mut events = calls;
            events.extend(terminal("max_tokens"));
            assert_eq!(
                fixture(events).await,
                [
                    Ok(StreamEvent::Usage(TokenUsage {
                        input_tokens: Some(7),
                        output_tokens: Some(4)
                    })),
                    Err(Error::OutputLimitReached(PROVIDER)),
                ]
            );
        }
    }

    #[tokio::test]
    async fn tool_without_arguments_is_proposed_with_an_empty_object() {
        for body in [
            vec![start(0, "tool_a"), close(0)],
            vec![start(0, "tool_a"), delta(0, ""), close(0)],
        ] {
            let mut events = body;
            events.extend(terminal("tool_use"));
            assert_eq!(
                fixture(events).await,
                [
                    Ok(StreamEvent::ToolCall(FunctionCall {
                        call_id: "tool_a".into(),
                        item_id: "tool_a".into(),
                        name: "find".into(),
                        arguments_json: "{}".into(),
                    })),
                    Ok(StreamEvent::Usage(TokenUsage {
                        input_tokens: Some(7),
                        output_tokens: Some(4)
                    }))
                ]
            );
        }
    }

    #[tokio::test]
    async fn tool_request_may_return_only_text_and_usage() {
        let mut events = vec![
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done"}}),
            close(0),
        ];
        events.extend(terminal("end_turn"));
        assert_eq!(
            fixture(events).await,
            [
                Ok(StreamEvent::TextDelta("Done".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(7),
                    output_tokens: Some(4)
                }))
            ]
        );
    }
}
