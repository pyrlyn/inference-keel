use super::STREAM_FAILED;
use inference_keel_core::{Error, FunctionCall, FunctionTool, StreamEvent};
use inference_keel_http::{MAX_FUNCTION_ARGUMENT_BYTES, MAX_FUNCTION_CALLS};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};

pub(super) fn definitions(tools: &[FunctionTool]) -> Result<Value, Error> {
    let schemas = inference_keel_http::function_schemas(tools)?;
    // GenerateContent has no documented equivalent of explicit strict=true.
    if tools.iter().any(|tool| tool.strict) {
        return Err(Error::InvalidToolDefinition);
    }
    let declarations: Vec<_> = tools
        .iter()
        .zip(schemas)
        .map(|(tool, schema)| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "parametersJsonSchema": schema,
            })
        })
        .collect();
    Ok(json!({"functionDeclarations": declarations}))
}

fn empty_args() -> Value {
    json!({})
}

#[derive(Deserialize)]
pub(super) struct WireCall {
    pub(super) id: Option<String>,
    name: String,
    #[serde(default = "empty_args")]
    args: Value,
}

pub(super) struct Calls {
    allowed: HashSet<String>,
    ids: HashSet<String>,
    pending: Vec<FunctionCall>,
    bytes: usize,
}

impl Calls {
    pub fn new(tools: &[FunctionTool]) -> Self {
        Self::from_names(tools.iter().map(|tool| tool.name.clone()))
    }

    pub fn from_names(names: impl Iterator<Item = String>) -> Self {
        Self {
            allowed: names.collect(),
            ids: HashSet::new(),
            pending: Vec::new(),
            bytes: 0,
        }
    }

    pub fn push(&mut self, call: WireCall) -> Result<(), Error> {
        if self.pending.len() >= MAX_FUNCTION_CALLS
            || !self.allowed.contains(&call.name)
            || !call.args.is_object()
        {
            return Err(STREAM_FAILED);
        }
        let arguments_json = call.args.to_string();
        self.bytes = self.bytes.saturating_add(arguments_json.len());
        if arguments_json.len() > MAX_FUNCTION_ARGUMENT_BYTES
            || self.bytes > 4 * MAX_FUNCTION_ARGUMENT_BYTES
        {
            return Err(STREAM_FAILED);
        }
        // Gemini may omit its wire ID. Only a stream-local correlation handle
        // is assigned in this case, never a provider ID or a replay token.
        let id = call
            .id
            .unwrap_or_else(|| format!("gemini-local-{}", self.pending.len()));
        if id.is_empty() || id.len() > 1024 || !self.ids.insert(id.clone()) {
            return Err(STREAM_FAILED);
        }
        self.pending.push(FunctionCall {
            item_id: id.clone(),
            call_id: id,
            name: call.name,
            arguments_json,
        });
        Ok(())
    }

    pub fn into_calls(self) -> Vec<FunctionCall> {
        self.pending
    }

    pub fn finish(self) -> VecDeque<StreamEvent> {
        self.into_calls()
            .into_iter()
            .map(StreamEvent::ToolCall)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use inference_keel_core::{TokenUsage, ToolRequest};
    use inference_keel_test_support::{Exchange, run};

    fn definition() -> FunctionTool {
        FunctionTool {
            name: "find".into(),
            description: "Find value".into(),
            parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}}}"#.into(),
            strict: false,
        }
    }

    async fn fixture(frames: Vec<Value>) -> Vec<Result<StreamEvent, Error>> {
        let payload = frames
            .into_iter()
            .map(|frame| format!("data: {frame}\n\n"))
            .collect::<String>();
        let exchange = Exchange::new(
            "POST /v1beta/models/fixture:streamGenerateContent?alt=sse HTTP/1.1",
            "text/event-stream",
            payload,
        )
        .header("x-goog-api-key", "synthetic-key")
        .header("accept", "text/event-stream")
        .json_fields(json!({
            "contents":[{"role":"user","parts":[{"text":"prompt"}]}],
            "tools":[{"functionDeclarations":[{"name":"find","description":"Find value",
                "parametersJsonSchema":{"type":"object","properties":{"q":{"type":"string"}}}}]}]
        }));
        run(vec![exchange], |client, base| async move {
            crate::stream_with_tools(
                &client,
                &format!("{base}/v1beta"),
                "synthetic-key",
                ToolRequest {
                    model: "fixture",
                    prompt: "prompt",
                    tools: &[definition()],
                },
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
        })
        .await
    }

    fn parts(parts: Vec<Value>) -> Value {
        json!({"candidates":[{"content":{"parts":parts}}]})
    }

    fn terminal() -> Value {
        json!({"candidates":[{"finishReason":"STOP"}]})
    }

    #[tokio::test]
    async fn parallel_same_name_calls_keep_order_and_distinct_handles() {
        let actual = fixture(vec![
            parts(vec![json!({"text":"private","thought":true}), json!({"text":"Working"})]),
            parts(vec![json!({"functionCall":{"id":"call-a","name":"find","args":{"q":"one"}},"thoughtSignature":"opaque"})]),
            parts(vec![json!({"functionCall":{"name":"find","args":{"q":"two"}}})]),
            terminal(),
            json!({"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":4}}),
        ]).await;
        let mut expected = vec![Ok(StreamEvent::TextDelta("Working".into()))];
        for (id, value) in [("call-a", "one"), ("gemini-local-1", "two")] {
            expected.push(Ok(StreamEvent::ToolCall(FunctionCall {
                item_id: id.into(),
                call_id: id.into(),
                name: "find".into(),
                arguments_json: json!({"q":value}).to_string(),
            })));
        }
        expected.push(Ok(StreamEvent::Usage(TokenUsage {
            input_tokens: Some(7),
            output_tokens: Some(4),
        })));
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn calls_never_escape_failed_or_incomplete_streams() {
        let call = json!({"functionCall":{"id":"call-a","name":"find","args":{}}});
        for suffix in [
            vec![],
            vec![json!({"candidates":[{"finishReason":"MAX_TOKENS"}]})],
            vec![json!({"candidates":[{"finishReason":"MALFORMED_FUNCTION_CALL"}]})],
            vec![terminal(), json!({"error":{"message":"redacted"}})],
            vec![terminal(), parts(vec![call.clone()])],
        ] {
            let mut frames = vec![parts(vec![call.clone()])];
            frames.extend(suffix);
            assert_eq!(fixture(frames).await, [Err(STREAM_FAILED)]);
        }
        for malformed in [
            vec![call.clone(), call.clone()],
            vec![json!({"functionCall":{"name":"unknown","args":{}}})],
            vec![json!({"functionCall":{"name":"find","args":[]}})],
            vec![json!({"functionCall":{"name":"find","args":null}})],
            vec![json!({"functionCall":{"name":"find","id":""}})],
            vec![
                json!({"functionCall":{"name":"find"}}),
                json!({"functionCall":{"name":"find","id":"gemini-local-0"}}),
            ],
        ] {
            assert_eq!(
                fixture(vec![parts(malformed), terminal()]).await,
                [Err(STREAM_FAILED)]
            );
        }
    }

    #[tokio::test]
    async fn tool_enabled_request_can_complete_with_text_only() {
        assert_eq!(
            fixture(vec![parts(vec![json!({"text":"Done"})]), terminal()]).await,
            [Ok(StreamEvent::TextDelta("Done".into()))]
        );
    }

    #[test]
    fn strict_tool_definition_is_not_silently_weakened() {
        let mut tool = definition();
        tool.strict = true;
        assert_eq!(definitions(&[tool]), Err(Error::InvalidToolDefinition));
    }
}
