use super::PROVIDER;
use inference_keel_core::{Error, FunctionTool};
use inference_keel_http::complete_calls::CompleteCalls;
use serde::Deserialize;
use serde_json::{Value, json};

pub(super) fn definitions(tools: &[FunctionTool]) -> Result<Vec<Value>, Error> {
    let schemas = inference_keel_http::function_schemas(tools)?;
    if tools.iter().any(|tool| tool.strict) {
        return Err(Error::InvalidToolDefinition);
    }
    Ok(tools.iter().zip(schemas).map(|(tool,schema)|json!({
        "type":"function","function":{"name":tool.name,"description":tool.description,"parameters":schema}
    })).collect())
}

pub(super) fn local_endpoint(endpoint: &str) -> Result<reqwest::Url, Error> {
    let error = Error::RequestFailed(PROVIDER);
    let url = reqwest::Url::parse(endpoint).map_err(|_| error)?;
    if url.scheme() != "http"
        || !matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/api/chat"
    {
        return Err(error);
    }
    Ok(url)
}

#[derive(Deserialize)]
pub(super) struct WireCall {
    pub(super) id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: WireFunction,
}
#[derive(Deserialize)]
struct WireFunction {
    #[serde(rename = "index")]
    _index: Option<u64>,
    name: String,
    arguments: Value,
}
impl WireCall {
    pub fn push(self, buffer: &mut CompleteCalls) -> Result<(), Error> {
        if self.kind.as_deref().is_some_and(|kind| kind != "function") {
            return Err(Error::StreamFailed(PROVIDER));
        }
        // The native stream provides complete call objects, appended in arrival
        // order. An optional index is not a globally unique call identifier.
        buffer.push(self.id, self.function.name, self.function.arguments)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use futures_util::StreamExt;
    use inference_keel_core::{FunctionCall, StreamEvent, TokenUsage, ToolRequest};
    use inference_keel_test_support::{Exchange, run};
    const FAILURE: Error = Error::StreamFailed(PROVIDER);

    pub(crate) fn definition() -> FunctionTool {
        FunctionTool {
            name: "find".into(),
            description: "Find value".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
            strict: false,
        }
    }
    async fn fixture(frames: Vec<Value>) -> Vec<Result<StreamEvent, Error>> {
        let payload = frames
            .into_iter()
            .map(|frame| format!("{frame}\n"))
            .collect::<String>();
        let exchange=Exchange::new("POST /api/chat HTTP/1.1","application/x-ndjson",payload)
            .absent_header("authorization").absent_header("x-api-key")
            .json_fields(json!({"model":"fixture","messages":[{"role":"user","content":"prompt"}],"stream":true,
                "tools":[{"type":"function","function":{"name":"find","description":"Find value","parameters":{"type":"object"}}}]}));
        run(vec![exchange], |client, base| async move {
            crate::stream_with_tools(
                &client,
                &format!("{base}/api/chat"),
                ToolRequest {
                    model: "fixture",
                    prompt: "prompt",
                    tools: &[definition()],
                },
                None,
            )
            .await
            .unwrap()
            .collect()
            .await
        })
        .await
    }
    pub(crate) fn call(id: Option<&str>, amount: u128) -> Value {
        let mut value = json!({"function":{"index":0,"name":"find","arguments":{"amount":amount}}});
        if let Some(id) = id {
            value["id"] = json!(id);
        }
        value
    }
    fn calls(items: Vec<Value>) -> Value {
        json!({"message":{"role":"assistant","tool_calls":items},"done":false})
    }
    fn terminal() -> Value {
        json!({"done":true,"done_reason":"stop","prompt_eval_count":7,"eval_count":4})
    }

    #[tokio::test]
    async fn native_calls_keep_order_and_optional_ids() {
        let actual=fixture(vec![json!({"message":{"role":"assistant","thinking":"hidden","content":"Working"},"done":false}),
            calls(vec![call(Some("native-a"),123456789012345678901234567890u128)]),
            calls(vec![call(None,2)]),terminal()]).await;
        let mut expected = vec![Ok(StreamEvent::TextDelta("Working".into()))];
        for (id, amount) in [
            ("native-a", 123456789012345678901234567890u128),
            ("ollama-local-1", 2),
        ] {
            expected.push(Ok(StreamEvent::ToolCall(FunctionCall {
                item_id: id.into(),
                call_id: id.into(),
                name: "find".into(),
                arguments_json: json!({"amount":amount}).to_string(),
            })));
        }
        expected.push(Ok(StreamEvent::Usage(TokenUsage {
            input_tokens: Some(7),
            output_tokens: Some(4),
        })));
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn invalid_or_incomplete_stream_never_releases_proposals() {
        let frame = calls(vec![call(Some("a"), 1)]);
        for suffix in [
            vec![],
            vec![json!({"error":"redacted"})],
            vec![terminal(), json!({"error":"redacted"})],
        ] {
            let mut frames = vec![frame.clone()];
            frames.extend(suffix);
            assert_eq!(fixture(frames).await, [Err(FAILURE)]);
        }
        for bad in [
            vec![call(Some("x"), 1), call(Some("x"), 2)],
            vec![call(None, 1), call(Some("ollama-local-0"), 2)],
            vec![json!({"function":{"name":"unknown","arguments":{}}})],
            vec![json!({"function":{"name":"find","arguments":[]}})],
            vec![json!({"function":{"name":"find","arguments":"{}"}})],
            vec![json!({"function":{"name":"find"}})],
            vec![json!({"type":"other","function":{"name":"find","arguments":{}}})],
        ] {
            assert_eq!(fixture(vec![calls(bad), terminal()]).await, [Err(FAILURE)]);
        }
    }

    #[tokio::test]
    async fn answer_that_reaches_the_limit_never_proposes_its_calls() {
        let ending = json!({"done":true,"done_reason":"length","eval_count":4});
        let usage = Ok(StreamEvent::Usage(TokenUsage {
            input_tokens: None,
            output_tokens: Some(4),
        }));
        for frames in [
            vec![ending.clone()],
            // After a complete call: the answer may have had more of them.
            vec![calls(vec![call(Some("a"), 1)]), ending],
        ] {
            assert_eq!(
                fixture(frames).await,
                [usage.clone(), Err(Error::OutputLimitReached(PROVIDER))]
            );
        }
    }

    #[tokio::test]
    async fn enabled_tools_can_return_ordinary_text() {
        assert_eq!(
            fixture(vec![json!({"message":{"content":"Done"},"done":true})]).await,
            [Ok(StreamEvent::TextDelta("Done".into()))]
        );
    }

    #[test]
    fn strict_and_nonloopback_endpoints_are_rejected() {
        let mut tool = definition();
        tool.strict = true;
        assert_eq!(definitions(&[tool]), Err(Error::InvalidToolDefinition));
        for url in [
            "https://ollama.com/api/chat",
            "http://example.com/api/chat",
            "http://user:pass@127.0.0.1/api/chat",
            "http://127.0.0.1/api/chat?key=x",
            "http://127.0.0.1/api/show",
        ] {
            assert!(local_endpoint(url).is_err());
        }
        assert!(local_endpoint("http://127.0.0.1:11434/api/chat").is_ok());
    }
}
