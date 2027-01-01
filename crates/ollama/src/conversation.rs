//! Completed native Ollama chat tool turns. No Cloud or automatic execution.
use super::{Options, PROVIDER, reached_limit, tools};
use inference_keel_core::{Capability, Error, FunctionResult, FunctionTool, TokenUsage, ToolTurn};
use inference_keel_http::{
    complete_calls::CompleteCalls,
    conversation::{Protocol, bounded_json},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU32,
};

const FAILED: Error = Error::RequestFailed(PROVIDER);
const UNSUPPORTED: Error = Error::Unsupported {
    provider: PROVIDER,
    capability: Capability::ToolResults,
};
const LOCAL_PREFIX: &str = "ollama-local-";

pub type Conversation = inference_keel_http::conversation::Conversation<ChatProtocol>;
pub struct ChatProtocol;

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    messages: &'a [Value],
    tools: &'a [Value],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<Options>,
}

#[derive(Deserialize)]
struct Response {
    done: bool,
    done_reason: Option<String>,
    message: Value,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    error: Option<Value>,
}

fn native_calls(message: &Value) -> impl Iterator<Item = &Value> {
    message["tool_calls"].as_array().into_iter().flatten()
}

impl Protocol for ChatProtocol {
    const PROVIDER: inference_keel_core::Provider = PROVIDER;
    fn definitions(tools: &[FunctionTool]) -> Result<Vec<Value>, Error> {
        tools::definitions(tools)
    }
    fn append_results(history: &mut Vec<Value>, results: &[&FunctionResult]) {
        // Shared ordered_results already proves exact cardinality and order.
        let messages=native_calls(history.last().expect("validated assistant message"))
            .zip(results).map(|(call,result)|{
                let mut message=json!({"role":"tool","tool_name":call["function"]["name"],"content":result.output});
                if let Some(id)=call["id"].as_str(){message["tool_call_id"]=json!(id);}
                message
            }).collect::<Vec<_>>();
        history.extend(messages);
    }
    fn body(
        model: &str,
        tools: &[Value],
        history: &[Value],
        max_output_tokens: Option<NonZeroU32>,
    ) -> Result<Vec<u8>, Error> {
        bounded_json(&Request {
            model,
            messages: history,
            tools,
            stream: false,
            options: Options::new(max_output_tokens),
        })
    }
    fn authenticated_request(
        http: &reqwest::Client,
        endpoint: &str,
        _api_key: &str,
        _model: &str,
    ) -> Result<reqwest::RequestBuilder, Error> {
        Ok(http.post(tools::local_endpoint(endpoint)?))
    }
    fn apply_response(
        bytes: &[u8],
        tools: &[Value],
        history: &mut Vec<Value>,
    ) -> Result<ToolTurn, Error> {
        let response: Response = serde_json::from_slice(bytes).map_err(|_| FAILED)?;
        let turn = validate_response(&response, tools, history)?;
        // Keep the entire accepted native assistant message, not just visible text.
        history.push(response.message);
        Ok(turn)
    }
}

fn validate_response(
    response: &Response,
    definitions: &[Value],
    history: &[Value],
) -> Result<ToolTurn, Error> {
    if response.done && response.error.is_none() && reached_limit(response.done_reason.as_deref()) {
        return Err(Error::OutputLimitReached(PROVIDER));
    }
    if !response.done
        || response.error.is_some()
        || response
            .done_reason
            .as_deref()
            .is_some_and(|reason| reason != "stop")
        || response.message["role"] != "assistant"
    {
        return Err(FAILED);
    }
    let message = response.message.as_object().ok_or(FAILED)?;
    if message
        .keys()
        .any(|key| !matches!(key.as_str(), "role" | "content" | "thinking" | "tool_calls"))
        || message
            .get("thinking")
            .is_some_and(|value| !value.is_string())
    {
        return Err(UNSUPPORTED);
    }
    let text = message
        .get("content")
        .map(|value| value.as_str().ok_or(FAILED))
        .transpose()?
        .unwrap_or_default()
        .to_owned();
    if message
        .get("tool_calls")
        .is_some_and(|value| !value.is_array())
    {
        return Err(FAILED);
    }
    let mut ids: HashSet<&str> = history
        .iter()
        .filter(|message| message["role"] == "assistant")
        .flat_map(native_calls)
        .filter_map(|call| call["id"].as_str())
        .collect();
    let names = definitions
        .iter()
        .filter_map(|definition| definition["function"]["name"].as_str().map(str::to_owned));
    let mut buffer = CompleteCalls::new(names, FAILED, LOCAL_PREFIX);
    let mut indexes: HashMap<&str, HashSet<u64>> = HashMap::new();
    for (position, wire) in native_calls(&response.message).enumerate() {
        let mut call: tools::WireCall = serde_json::from_value(wire.clone()).map_err(|_| FAILED)?;
        if wire
            .as_object()
            .ok_or(FAILED)?
            .keys()
            .any(|key| !matches!(key.as_str(), "id" | "type" | "function"))
            || wire["function"]
                .as_object()
                .ok_or(FAILED)?
                .keys()
                .any(|key| !matches!(key.as_str(), "index" | "name" | "arguments"))
        {
            return Err(UNSUPPORTED);
        }
        if let Some(id) = wire.get("id") {
            let id = id.as_str().ok_or(FAILED)?;
            if id.starts_with(LOCAL_PREFIX) || !ids.insert(id) {
                return Err(FAILED);
            }
        } else {
            // Native documented same-name results follow assistant call order.
            // Contradictory repeated explicit indexes without IDs are ambiguous.
            if let Some(index) = wire["function"].get("index") {
                let name = wire["function"]["name"].as_str().ok_or(FAILED)?;
                let index = index.as_u64().ok_or(FAILED)?;
                if !indexes.entry(name).or_default().insert(index) {
                    return Err(UNSUPPORTED);
                }
            }
            call.id = Some(format!("{LOCAL_PREFIX}{}-{position}", history.len()));
        }
        call.push(&mut buffer).map_err(|_| FAILED)?;
    }
    let calls = buffer.into_calls();
    if calls.is_empty() && !message.contains_key("content") {
        return Err(FAILED);
    }
    Ok(ToolTurn {
        text,
        calls,
        usage: (response.prompt_eval_count.is_some() || response.eval_count.is_some()).then_some(
            TokenUsage {
                input_tokens: response.prompt_eval_count,
                output_tokens: response.eval_count,
            },
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tests::{call, definition};
    use inference_keel_core::ToolRequest;
    use inference_keel_test_support::{Exchange, assert_two_call_retry, run};

    fn prompt() -> Value {
        json!({"role":"user","content":"prompt"})
    }
    fn response(message: Value, done: bool, reason: &str) -> String {
        json!({"message":message,"done":done,"done_reason":reason,"prompt_eval_count":7,"eval_count":4}).to_string()
    }
    fn assistant(items: Vec<Value>) -> Value {
        json!({"role":"assistant","content":"Checking","thinking":"opaque thinking","tool_calls":items})
    }
    fn exchange(messages: Vec<Value>, body: String) -> Exchange<'static> {
        Exchange::new("POST /api/chat HTTP/1.1","application/json",body)
            .absent_header("authorization").absent_header("x-api-key")
            .json_fields(json!({"model":"fixture","messages":messages,"stream":false,
                "tools":[{"type":"function","function":{"name":"find","description":"Find value","parameters":{"type":"object"}}}]}))
    }
    async fn start(client: &reqwest::Client, endpoint: &str) -> Result<Conversation, Error> {
        Conversation::start(
            client,
            endpoint,
            "synthetic-key",
            ToolRequest {
                model: "fixture",
                prompt: "prompt",
                tools: &[definition()],
            },
            None,
        )
        .await
    }
    #[tokio::test]
    async fn native_replay_keeps_thinking_and_optional_ids_in_model_order() {
        for first_id in [Some("native-a"), None] {
            let mut second = call(None, 2);
            second["function"]["index"] = json!(1);
            let message = assistant(vec![
                call(first_id, 123456789012345678901234567890u128),
                second,
            ]);
            let mut first_result = json!({"role":"tool","tool_name":"find","content":"A"});
            if let Some(id) = first_id {
                first_result["tool_call_id"] = json!(id);
            }
            let replay = vec![
                prompt(),
                message.clone(),
                first_result,
                json!({"role":"tool","tool_name":"find","content":"B"}),
            ];
            let fixtures = vec![
                exchange(vec![prompt()], response(message, true, "stop")),
                exchange(
                    replay.clone(),
                    response(assistant(vec![call(None, 3)]), true, "length"),
                ),
                exchange(
                    replay,
                    response(json!({"role":"assistant","content":"Done"}), true, "stop"),
                ),
            ];
            run(fixtures, |client, base| async move {
                let endpoint = format!("{base}/api/chat");
                let mut conv = start(&client, &endpoint).await.unwrap();
                let turn = conv.turn();
                assert_eq!(turn.text, "Checking");
                assert_eq!(
                    turn.calls[0].call_id,
                    first_id.unwrap_or("ollama-local-1-0")
                );
                assert_eq!(turn.calls[1].call_id, "ollama-local-1-1");
                assert_eq!(
                    turn.calls[0].arguments_json,
                    r#"{"amount":123456789012345678901234567890}"#
                );
                assert_two_call_retry(
                    &mut conv,
                    &client,
                    &endpoint,
                    Error::OutputLimitReached(PROVIDER),
                    ToolTurn {
                        text: "Done".into(),
                        calls: vec![],
                        usage: Some(TokenUsage {
                            input_tokens: Some(7),
                            output_tokens: Some(4),
                        }),
                    },
                )
                .await;
            })
            .await;
        }
    }
    #[tokio::test]
    async fn malformed_ambiguous_or_incomplete_turn_never_constructs_state() {
        let cases = [
            (
                response(assistant(vec![call(None, 1)]), false, "stop"),
                FAILED,
            ),
            (
                response(assistant(vec![call(None, 1)]), true, "length"),
                Error::OutputLimitReached(PROVIDER),
            ),
            (
                response(
                    assistant(vec![call(Some("x"), 1), call(Some("x"), 2)]),
                    true,
                    "stop",
                ),
                FAILED,
            ),
            (
                response(
                    assistant(vec![call(Some("ollama-local-1-0"), 1)]),
                    true,
                    "stop",
                ),
                FAILED,
            ),
            (
                response(assistant(vec![call(None, 1), call(None, 2)]), true, "stop"),
                UNSUPPORTED,
            ),
            (
                response(
                    assistant(vec![json!({"function":{"name":"find","arguments":[]}})]),
                    true,
                    "stop",
                ),
                FAILED,
            ),
            (
                response(
                    assistant(vec![json!({"function":{"name":"unknown","arguments":{}}})]),
                    true,
                    "stop",
                ),
                FAILED,
            ),
            (
                response(
                    assistant(vec![
                        json!({"id":null,"function":{"name":"find","arguments":{}}}),
                    ]),
                    true,
                    "stop",
                ),
                FAILED,
            ),
            (
                response(
                    json!({"role":"assistant","images":["opaque"]}),
                    true,
                    "stop",
                ),
                UNSUPPORTED,
            ),
            (
                response(
                    json!({"role":"assistant","thinking":42,"content":"not exposed"}),
                    true,
                    "stop",
                ),
                UNSUPPORTED,
            ),
            ("{invalid".into(), FAILED),
        ];
        for (body, expected) in cases {
            run(vec![exchange(vec![prompt()],body)],|client,base|async move{
                assert!(matches!(start(&client,&format!("{base}/api/chat")).await,Err(error) if error==expected));
            }).await;
        }
    }
    #[test]
    fn later_local_handles_are_distinct_and_provider_ids_cannot_repeat() {
        let definitions = ChatProtocol::definitions(&[definition()]).unwrap();
        let history = vec![
            prompt(),
            assistant(vec![call(Some("old"), 1)]),
            json!({"role":"tool","tool_name":"find","tool_call_id":"old","content":"A"}),
        ];
        let current: Response =
            serde_json::from_str(&response(assistant(vec![call(None, 2)]), true, "stop")).unwrap();
        assert_eq!(
            validate_response(&current, &definitions, &history)
                .unwrap()
                .calls[0]
                .call_id,
            "ollama-local-3-0"
        );
        let repeated: Response = serde_json::from_str(&response(
            assistant(vec![call(Some("old"), 2)]),
            true,
            "stop",
        ))
        .unwrap();
        assert_eq!(
            validate_response(&repeated, &definitions, &history),
            Err(FAILED)
        );
    }
}
