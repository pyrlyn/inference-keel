//! Stateless, caller-driven function result continuation. No provider state or
//! credential is persisted; opaque replay data is private and never formatted.
use super::{IncompleteDetails, PROVIDER, RawUsage, reached_limit, tools};
use inference_keel_core::{Capability, Error, FunctionResult, ToolTurn};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, num::NonZeroU32};

#[cfg(test)]
use inference_keel_http::conversation::{LIMIT, ordered_results};
use inference_keel_http::conversation::{Protocol, bounded_json};
const FAILED: Error = Error::RequestFailed(PROVIDER);
const UNSUPPORTED: Error = Error::Unsupported {
    provider: PROVIDER,
    capability: Capability::ToolResults,
};

/// A private local conversation using the native ResponsesProtocol wire format.
pub type Conversation = inference_keel_http::conversation::Conversation<ResponsesProtocol>;

/// Native provider protocol; not an application-level tool execution API.
pub struct ResponsesProtocol;

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    tools: &'a [Value],
    input: &'a [Value],
    store: bool,
    include: [&'static str; 1],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<NonZeroU32>,
}

#[derive(Deserialize)]
struct Response {
    status: String,
    incomplete_details: Option<IncompleteDetails>,
    output: Vec<Value>,
    usage: Option<RawUsage>,
}

impl Protocol for ResponsesProtocol {
    fn definitions(tools: &[inference_keel_core::FunctionTool]) -> Result<Vec<Value>, Error> {
        tools::definitions(tools)
    }

    fn append_results(history: &mut Vec<Value>, results: &[&FunctionResult]) {
        history.extend(results.iter().map(|result| json!({"type":"function_call_output","call_id":result.call_id,"output":result.output})));
    }

    const PROVIDER: inference_keel_core::Provider = PROVIDER;

    fn body(
        model: &str,
        tools: &[Value],
        history: &[Value],
        max_output_tokens: Option<NonZeroU32>,
    ) -> Result<Vec<u8>, Error> {
        bounded_json(&Request {
            model,
            tools,
            input: history,
            store: false,
            include: ["reasoning.encrypted_content"],
            stream: false,
            max_output_tokens,
        })
    }

    fn authenticated_request(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        _model: &str,
    ) -> Result<reqwest::RequestBuilder, Error> {
        if api_key.trim().is_empty() {
            return Err(FAILED);
        }
        Ok(http.post(endpoint).bearer_auth(api_key))
    }

    fn apply_response(
        bytes: &[u8],
        tools: &[Value],
        history: &mut Vec<Value>,
    ) -> Result<ToolTurn, Error> {
        let response: Response = serde_json::from_slice(bytes).map_err(|_| FAILED)?;
        let turn = validate_response(&response, tools, history)?;
        history.extend(response.output);
        Ok(turn)
    }
}

fn validate_response(
    response: &Response,
    definitions: &[Value],
    history: &[Value],
) -> Result<ToolTurn, Error> {
    if response.status == "incomplete" && reached_limit(response.incomplete_details.as_ref()) {
        return Err(Error::OutputLimitReached(PROVIDER));
    }
    if response.status != "completed" {
        return Err(FAILED);
    }
    let mut call_ids: HashSet<&str> = history
        .iter()
        .filter(|item| item["type"] == "function_call")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    let mut item_ids: HashSet<&str> = history
        .iter()
        .filter_map(|item| item.get("id").and_then(Value::as_str))
        .collect();
    let mut calls = Vec::new();
    let mut text = String::new();
    for item in &response.output {
        let id = item["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or(FAILED)?;
        if !item_ids.insert(id) || item["status"].as_str().is_some_and(|s| s != "completed") {
            return Err(FAILED);
        }
        match item["type"].as_str() {
            Some("message") => {
                if item["role"] != "assistant" {
                    return Err(FAILED);
                }
                for content in item["content"].as_array().ok_or(FAILED)? {
                    if content["type"] != "output_text" {
                        return Err(UNSUPPORTED);
                    }
                    text.push_str(content["text"].as_str().ok_or(FAILED)?);
                }
            }
            Some("reasoning") => {
                // Refuse continuation if the model does not provide replayable
                // reasoning; never switch to stored state or expose internals.
                if !item["encrypted_content"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
                {
                    return Err(UNSUPPORTED);
                }
            }
            Some("function_call") => {
                let call = serde_json::from_value::<tools::Item>(item.clone())
                    .map_err(|_| FAILED)?
                    .into_call()
                    .map_err(|_| FAILED)?;
                if calls.len() >= tools::MAX_CALLS
                    || !definitions.iter().any(|d| d["name"] == call.name)
                    || !tools::json_object(&call.arguments_json)
                    || !call_ids.insert(item["call_id"].as_str().ok_or(FAILED)?)
                {
                    return Err(FAILED);
                }
                calls.push(call);
            }
            _ => return Err(UNSUPPORTED),
        }
    }
    let usage = response.usage.as_ref().and_then(RawUsage::normalized);
    Ok(ToolTurn { text, calls, usage })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_core::{FunctionTool, TokenUsage, ToolRequest};
    use inference_keel_test_support::{Exchange, assert_two_call_retry, run};

    fn definition() -> FunctionTool {
        FunctionTool {
            name: "lookup".into(),
            description: "Find a value".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
            strict: false,
        }
    }

    fn call(id: &str) -> Value {
        json!({"type":"function_call","id":format!("fc_{id}"),"call_id":format!("call_{id}"),
            "name":"lookup","arguments":"{}","status":"completed"})
    }

    fn message(text: &str) -> Value {
        json!({"type":"message","id":"msg_final","role":"assistant","status":"completed",
            "phase":"final_answer","content":[{"type":"output_text","text":text,"annotations":[]}]})
    }

    fn reasoning() -> Value {
        json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"synthetic-opaque-token"})
    }

    fn response(output: Vec<Value>, status: &str) -> String {
        json!({"status":status,"output":output,"usage":{"input_tokens":4,"output_tokens":2}})
            .to_string()
    }

    fn exchange(input: Vec<Value>, body: String) -> Exchange<'static> {
        Exchange::new("POST /v1/responses HTTP/1.1", "application/json", body)
            .header("authorization", "Bearer synthetic-key")
            .json_fields(json!({
                "model":"fixture","input":input,"store":false,"stream":false,
                "include":["reasoning.encrypted_content"],
                "tools":[{"type":"function","name":"lookup","description":"Find a value",
                    "parameters":{"type":"object"},"strict":false}]
            }))
    }

    fn prompt() -> Value {
        json!({"role":"user","content":"find values"})
    }

    fn result(id: &str, output: &str) -> FunctionResult {
        FunctionResult {
            call_id: format!("call_{id}"),
            output: output.into(),
        }
    }

    async fn start(client: &reqwest::Client, endpoint: &str) -> Result<Conversation, Error> {
        Conversation::start(
            client,
            endpoint,
            "synthetic-key",
            ToolRequest {
                model: "fixture",
                prompt: "find values",
                tools: &[definition()],
            },
            None,
        )
        .await
    }

    #[tokio::test]
    async fn explicit_results_replay_original_inputs_and_opaque_output_with_retry() {
        let mut commentary = message("Looking up");
        commentary["id"] = json!("msg_prior");
        commentary["phase"] = json!("commentary");
        let output = vec![reasoning(), commentary, call("a"), call("b")];
        let mut replay = vec![prompt()];
        replay.extend(output.clone());
        replay.extend([
            json!({"type":"function_call_output","call_id":"call_a","output":"A"}),
            json!({"type":"function_call_output","call_id":"call_b","output":"B"}),
        ]);
        let exchanges = vec![
            exchange(vec![prompt()], response(output, "completed")),
            exchange(replay.clone(), response(vec![], "failed")),
            exchange(replay, response(vec![message("Done")], "completed")),
        ];
        run(exchanges, |client, base| async move {
            let endpoint = format!("{base}/v1/responses");
            let mut conversation = start(&client, &endpoint).await.unwrap();
            let original = conversation.turn().clone();
            assert_eq!(
                original
                    .calls
                    .iter()
                    .map(|c| c.call_id.as_str())
                    .collect::<Vec<_>>(),
                ["call_a", "call_b"]
            );
            assert_two_call_retry(
                &mut conversation,
                &client,
                &endpoint,
                FAILED,
                ToolTurn {
                    text: "Done".into(),
                    calls: vec![],
                    usage: Some(TokenUsage {
                        input_tokens: Some(4),
                        output_tokens: Some(2),
                    }),
                },
            )
            .await;
        })
        .await;
    }

    #[tokio::test]
    async fn unreplayable_or_invalid_output_never_creates_conversation() {
        let invalid_cases = [
            (
                vec![
                    json!({"type":"reasoning","id":"rs_1","summary":[]}),
                    call("a"),
                ],
                UNSUPPORTED,
            ),
            (
                vec![json!({"type":"unknown_tool","id":"unknown"})],
                UNSUPPORTED,
            ),
            (vec![call("a"), call("a")], FAILED),
            (
                vec![
                    json!({"type":"function_call","id":"fc_x","call_id":"call_x","name":"unlisted","arguments":"{}"}),
                ],
                FAILED,
            ),
            (
                vec![
                    json!({"type":"function_call","id":"fc_x","call_id":"call_x","name":"lookup","arguments":"[]"}),
                ],
                FAILED,
            ),
        ];
        for (output, expected) in invalid_cases {
            run(vec![exchange(vec![prompt()],response(output,"completed"))],|client,base| async move {
                assert!(matches!(start(&client,&format!("{base}/v1/responses")).await,Err(error) if error == expected));
            }).await;
        }
    }

    #[tokio::test]
    async fn turn_that_reaches_the_limit_is_not_a_failed_request() {
        for (reason, expected) in [
            ("max_output_tokens", Error::OutputLimitReached(PROVIDER)),
            ("content_filter", FAILED),
        ] {
            let body = json!({"status":"incomplete","incomplete_details":{"reason":reason},
                "output":[call("a")]});
            let fixtures = vec![exchange(vec![prompt()], body.to_string())];
            run(fixtures, |client, base| async move {
                let result = start(&client, &format!("{base}/v1/responses")).await;
                assert_eq!(result.err(), Some(expected));
            })
            .await;
        }
    }

    #[test]
    fn rejects_reused_call_ids_from_earlier_turns() {
        let history = vec![prompt(), call("a")];
        let definitions = tools::definitions(&[definition()]).unwrap();
        let duplicate = Response {
            status: "completed".into(),
            incomplete_details: None,
            output: vec![call("a")],
            usage: None,
        };
        assert_eq!(
            validate_response(&duplicate, &definitions, &history),
            Err(FAILED)
        );
        let mut repeated = call("a");
        repeated["id"] = json!("fc_different");
        let duplicate = Response {
            output: vec![repeated],
            ..duplicate
        };
        assert_eq!(
            validate_response(&duplicate, &definitions, &history),
            Err(FAILED)
        );
    }

    #[test]
    fn context_limit_prevents_oversized_results_and_serialization() {
        assert_eq!(
            bounded_json(&"x".repeat(LIMIT)),
            Err(Error::ToolContextTooLarge)
        );
        let item = serde_json::from_value::<tools::Item>(call("a"))
            .unwrap()
            .into_call()
            .unwrap();
        assert_eq!(
            ordered_results(&[item], &[result("a", &"x".repeat(LIMIT))]),
            Err(Error::ToolContextTooLarge)
        );
    }
}
