//! Completed local tool turns using native Messages replay.
use super::{EFFORT_API_VERSION, MAX_OUTPUT_TOKENS, PROVIDER, Usage, tools};
use inference_keel_core::{Capability, Error, FunctionCall, FunctionResult, ToolRequest, ToolTurn};
use inference_keel_http::{
    MAX_FUNCTION_ARGUMENT_BYTES, MAX_FUNCTION_CALLS,
    conversation::{State, bounded_json, ordered_results, validate_input},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

const FAILED: Error = Error::RequestFailed(PROVIDER);
const UNSUPPORTED: Error = Error::Unsupported {
    provider: PROVIDER,
    capability: Capability::ToolResults,
};

/// Private replay state; no Debug or serialization, no stored key.
pub struct Conversation {
    state: State,
}

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    tools: &'a [Value],
    messages: &'a [Value],
    max_tokens: u32,
    stream: bool,
}

impl<'a> Request<'a> {
    fn new(model: &'a str, tools: &'a [Value], messages: &'a [Value]) -> Self {
        Self {
            model,
            tools,
            messages,
            max_tokens: MAX_OUTPUT_TOKENS,
            stream: false,
        }
    }
}

#[derive(Deserialize)]
struct Response {
    role: String,
    stop_reason: String,
    content: Vec<Value>,
    usage: Option<Usage>,
}

impl Conversation {
    pub async fn start(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        input: ToolRequest<'_>,
    ) -> Result<Self, Error> {
        validate_input(input)?;
        let tools = tools::definitions(input.tools)?;
        let history = vec![json!({"role":"user","content":input.prompt})];
        let (history, turn) =
            request(http, endpoint, api_key, input.model, &tools, history).await?;
        Ok(Self {
            state: State::new(input.model, tools, history, turn),
        })
    }

    pub fn turn(&self) -> &ToolTurn {
        &self.state.turn
    }

    pub async fn submit(
        &mut self,
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        results: &[FunctionResult],
    ) -> Result<&ToolTurn, Error> {
        let ordered = ordered_results(&self.state.turn.calls, results)?;
        let content=ordered.into_iter().map(|result|json!({"type":"tool_result","tool_use_id":result.call_id,"content":result.output})).collect::<Vec<_>>();
        let mut history = self.state.history.clone();
        history.push(json!({"role":"user","content":content}));
        let (history, turn) = request(
            http,
            endpoint,
            api_key,
            &self.state.model,
            &self.state.tools,
            history,
        )
        .await?;
        Ok(self.state.commit(history, turn))
    }
}

async fn request(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    tools: &[Value],
    mut history: Vec<Value>,
) -> Result<(Vec<Value>, ToolTurn), Error> {
    let mut key = reqwest::header::HeaderValue::from_str(api_key)
        .ok()
        .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(FAILED)?;
    key.set_sensitive(true);
    let body = bounded_json(&Request::new(model, tools, &history))?;
    let bytes = inference_keel_http::report_bytes(
        http.post(endpoint)
            .header("x-api-key", key)
            .header("anthropic-version", EFFORT_API_VERSION)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body),
        PROVIDER,
    )
    .await?;
    let response: Response = serde_json::from_slice(&bytes).map_err(|_| FAILED)?;
    let turn = validate_response(&response, tools, &history)?;
    // Preserve the entire native assistant message, never reconstruct its
    // signed thinking blocks from normalized output.
    history.push(json!({"role":"assistant","content":response.content}));
    bounded_json(&Request::new(model, tools, &history))?;
    Ok((history, turn))
}

fn validate_response(
    response: &Response,
    definitions: &[Value],
    history: &[Value],
) -> Result<ToolTurn, Error> {
    if response.role != "assistant"
        || !matches!(
            response.stop_reason.as_str(),
            "tool_use" | "end_turn" | "stop_sequence"
        )
    {
        return Err(FAILED);
    }
    let mut ids: HashSet<&str> = history
        .iter()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|block| block["type"] == "tool_use")
        .filter_map(|block| block["id"].as_str())
        .collect();
    let mut calls = Vec::new();
    let mut text = String::new();
    for block in &response.content {
        match block["type"].as_str() {
            Some("text") => text.push_str(block["text"].as_str().ok_or(FAILED)?),
            Some("thinking") => {
                if block["thinking"].as_str().is_none()
                    || !block["signature"].as_str().is_some_and(|s| !s.is_empty())
                {
                    return Err(UNSUPPORTED);
                }
            }
            Some("redacted_thinking") => {
                if !block["data"].as_str().is_some_and(|s| !s.is_empty()) {
                    return Err(UNSUPPORTED);
                }
            }
            Some("tool_use") => {
                let id = block["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or(FAILED)?;
                let name = block["name"].as_str().ok_or(FAILED)?;
                if calls.len() >= MAX_FUNCTION_CALLS
                    || !ids.insert(id)
                    || !definitions
                        .iter()
                        .any(|definition| definition["name"] == name)
                    || !block["input"].is_object()
                    || block
                        .get("toolset_name")
                        .is_some_and(|value| !value.is_null())
                    || block
                        .get("caller")
                        .is_some_and(|caller| !caller.is_null() && caller["type"] != "direct")
                {
                    return Err(FAILED);
                }
                let arguments_json = serde_json::to_string(&block["input"]).map_err(|_| FAILED)?;
                if arguments_json.len() > MAX_FUNCTION_ARGUMENT_BYTES {
                    return Err(FAILED);
                }
                calls.push(FunctionCall {
                    item_id: id.into(),
                    call_id: id.into(),
                    name: name.into(),
                    arguments_json,
                });
            }
            _ => return Err(UNSUPPORTED),
        }
    }
    if (response.stop_reason == "tool_use") == calls.is_empty() {
        return Err(FAILED);
    }
    let usage = response
        .usage
        .as_ref()
        .map(Usage::normalized)
        .transpose()
        .map_err(|_| FAILED)?
        .flatten();
    Ok(ToolTurn { text, calls, usage })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_core::{FunctionTool, TokenUsage};
    use inference_keel_test_support::{Exchange, run};

    fn tool() -> FunctionTool {
        FunctionTool {
            name: "find".into(),
            description: "Find value".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
            strict: false,
        }
    }
    fn call(id: &str) -> Value {
        json!({"type":"tool_use","id":id,"name":"find","input":{"amount":123456789012345678901234567890u128},"caller":{"type":"direct"}})
    }
    fn response(content: Vec<Value>, reason: &str) -> String {
        json!({"role":"assistant","content":content,"stop_reason":reason,
            "usage":{"input_tokens":5,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens":4}}).to_string()
    }
    fn exchange(messages: Vec<Value>, body: String) -> Exchange<'static> {
        Exchange::new("POST /v1/messages HTTP/1.1","application/json",body)
            .header("x-api-key","synthetic-key")
            .header("anthropic-version","2026-10-21")
            .json_fields(json!({"model":"fixture","messages":messages,"max_tokens":1024,"stream":false,
                "tools":[{"name":"find","description":"Find value","input_schema":{"type":"object"},"strict":false}]}))
    }

    async fn start(client: &reqwest::Client, endpoint: &str) -> Result<Conversation, Error> {
        Conversation::start(
            client,
            endpoint,
            "synthetic-key",
            ToolRequest {
                model: "fixture",
                prompt: "prompt",
                tools: &[tool()],
            },
        )
        .await
    }

    fn result(id: &str, output: &str) -> FunctionResult {
        FunctionResult {
            call_id: id.into(),
            output: output.into(),
        }
    }

    #[tokio::test]
    async fn native_tool_results_follow_complete_signed_assistant_message_and_can_retry() {
        let prompt = json!({"role":"user","content":"prompt"});
        let content = vec![
            json!({"type":"thinking","thinking":"","signature":"fixture-signature","display":"omitted"}),
            json!({"type":"redacted_thinking","data":"fixture-redacted"}),
            json!({"type":"text","text":"Checking","citations":null}),
            call("tool_a"),
            call("tool_b"),
        ];
        let replay = vec![
            prompt.clone(),
            json!({"role":"assistant","content":content}),
            json!({"role":"user","content":[
                {"type":"tool_result","tool_use_id":"tool_a","content":"A"},
                {"type":"tool_result","tool_use_id":"tool_b","content":"B"}
            ]}),
        ];
        let fixtures = vec![
            exchange(vec![prompt], response(content, "tool_use")),
            exchange(replay.clone(), response(vec![call("tool_c")], "max_tokens")),
            exchange(
                replay,
                response(vec![json!({"type":"text","text":"Done"})], "end_turn"),
            ),
        ];
        run(fixtures, |client, base| async move {
            let endpoint = format!("{base}/v1/messages");
            let mut conversation = start(&client, &endpoint).await.unwrap();
            let prior = conversation.turn().clone();
            assert_eq!(prior.text, "Checking");
            assert_eq!(prior.calls[0].call_id, "tool_a");
            assert_eq!(prior.calls[1].item_id, "tool_b");
            assert_eq!(
                prior.calls[0].arguments_json,
                r#"{"amount":123456789012345678901234567890}"#
            );
            for invalid in [
                vec![],
                vec![result("tool_a", "A")],
                vec![result("tool_a", "A"), result("tool_a", "B")],
                vec![result("tool_a", "A"), result("unknown", "B")],
            ] {
                assert_eq!(
                    conversation
                        .submit(&client, &endpoint, "synthetic-key", &invalid)
                        .await,
                    Err(Error::InvalidToolResults)
                );
            }
            let results = [result("tool_b", "B"), result("tool_a", "A")];
            assert_eq!(
                conversation
                    .submit(&client, &endpoint, "synthetic-key", &results)
                    .await,
                Err(FAILED)
            );
            assert_eq!(conversation.turn(), &prior);
            let final_turn = conversation
                .submit(&client, &endpoint, "synthetic-key", &results)
                .await
                .unwrap();
            assert_eq!(
                final_turn,
                &ToolTurn {
                    text: "Done".into(),
                    calls: vec![],
                    usage: Some(TokenUsage {
                        input_tokens: Some(10),
                        output_tokens: Some(4)
                    })
                }
            );
            assert_eq!(
                conversation
                    .submit(&client, &endpoint, "synthetic-key", &results)
                    .await,
                Err(Error::InvalidToolResults)
            );
        })
        .await;
    }

    #[tokio::test]
    async fn malformed_unsupported_and_incomplete_responses_never_create_state() {
        let cases = [
            (response(vec![call("x")], "max_tokens"), FAILED),
            (response(vec![call("x")], "end_turn"), FAILED),
            (response(vec![], "tool_use"), FAILED),
            (response(vec![call("x"), call("x")], "tool_use"), FAILED),
            (
                response(
                    vec![
                        json!({"type":"thinking","thinking":"missing signature"}),
                        call("x"),
                    ],
                    "tool_use",
                ),
                UNSUPPORTED,
            ),
            (
                response(
                    vec![json!({"type":"redacted_thinking","data":""}), call("x")],
                    "tool_use",
                ),
                UNSUPPORTED,
            ),
            (
                response(
                    vec![json!({"type":"server_tool_use","id":"unknown"})],
                    "end_turn",
                ),
                UNSUPPORTED,
            ),
            (
                response(
                    vec![json!({"type":"tool_use","id":"x","name":"unknown","input":{}})],
                    "tool_use",
                ),
                FAILED,
            ),
            (
                response(
                    vec![json!({"type":"tool_use","id":"x","name":"find","input":[]})],
                    "tool_use",
                ),
                FAILED,
            ),
            ("{invalid".into(), FAILED),
        ];
        for (body, expected) in cases {
            run(vec![exchange(vec![json!({"role":"user","content":"prompt"})],body)],|client,base|async move{
                assert!(matches!(start(&client,&format!("{base}/v1/messages")).await,Err(error) if error==expected));
            }).await;
        }
    }

    #[test]
    fn old_tool_ids_cannot_be_reused_within_later_turns() {
        let defs = tools::definitions(&[tool()]).unwrap();
        let history = [json!({"role":"assistant","content":[call("old")]})];
        let current: Response =
            serde_json::from_str(&response(vec![call("old")], "tool_use")).unwrap();
        assert_eq!(validate_response(&current, &defs, &history), Err(FAILED));
    }
}
