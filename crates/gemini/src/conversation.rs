//! Completed tool turns with native GenerateContent replay.
use super::{PROVIDER, Usage, content_url, generation_config, tools};
use inference_keel_core::{Capability, Error, FunctionResult, FunctionTool, TokenUsage, ToolTurn};
use inference_keel_http::conversation::{Protocol, bounded_json};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, num::NonZeroU32};

const FAILED: Error = Error::RequestFailed(PROVIDER);
const UNSUPPORTED: Error = Error::Unsupported {
    provider: PROVIDER,
    capability: Capability::ToolResults,
};
const LOCAL_PREFIX: &str = "gemini-local-";

pub type Conversation = inference_keel_http::conversation::Conversation<GenerateContentProtocol>;
pub struct GenerateContentProtocol;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Response {
    candidates: Vec<Candidate>,
    usage_metadata: Option<Usage>,
    error: Option<Value>,
    prompt_feedback: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    #[serde(default)]
    index: usize,
    // Absent when the output limit is reached before any content.
    #[serde(default)]
    content: Value,
    finish_reason: String,
}

fn native_calls(content: &Value) -> impl Iterator<Item = &Value> {
    content["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|part| part.get("functionCall"))
}

impl Protocol for GenerateContentProtocol {
    const PROVIDER: inference_keel_core::Provider = PROVIDER;

    fn definitions(tools: &[FunctionTool]) -> Result<Vec<Value>, Error> {
        Ok(vec![tools::definitions(tools)?])
    }

    fn initial_history(prompt: &str) -> Vec<Value> {
        vec![json!({"role":"user","parts":[{"text":prompt}]})]
    }

    fn append_results(history: &mut Vec<Value>, results: &[&FunctionResult]) {
        // Previous accepted turn and shared ordered_results guarantee paired,
        // complete, ordered results. Only original native IDs go on the wire.
        let parts = native_calls(history.last().expect("accepted model turn"))
            .zip(results)
            .map(|(call, result)| {
                let mut response = json!({"name":call["name"],"response":{"output":result.output}});
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    response["id"] = json!(id);
                }
                json!({"functionResponse":response})
            })
            .collect::<Vec<_>>();
        history.push(json!({"role":"user","parts":parts}));
    }

    fn body(
        _model: &str,
        tools: &[Value],
        history: &[Value],
        max_output_tokens: Option<NonZeroU32>,
    ) -> Result<Vec<u8>, Error> {
        #[derive(Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none", rename = "generationConfig")]
            generation_config: Option<Value>,
            tools: &'a [Value],
            contents: &'a [Value],
        }
        bounded_json(&Body {
            generation_config: generation_config(None, max_output_tokens),
            tools,
            contents: history,
        })
    }

    fn authenticated_request(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Result<reqwest::RequestBuilder, Error> {
        let mut key = reqwest::header::HeaderValue::from_str(api_key)
            .ok()
            .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
            .ok_or(FAILED)?;
        key.set_sensitive(true);
        Ok(http
            .post(content_url(endpoint, model, false)?)
            .header("x-goog-api-key", key))
    }

    fn apply_response(
        bytes: &[u8],
        tools: &[Value],
        history: &mut Vec<Value>,
    ) -> Result<ToolTurn, Error> {
        let response: Response = serde_json::from_slice(bytes).map_err(|_| FAILED)?;
        let turn = validate_response(&response, tools, history)?;
        // Preserve full native ordered parts, including thought signatures.
        history.push(
            response
                .candidates
                .into_iter()
                .next()
                .ok_or(FAILED)?
                .content,
        );
        Ok(turn)
    }
}

fn validate_response(
    response: &Response,
    definitions: &[Value],
    history: &[Value],
) -> Result<ToolTurn, Error> {
    if response.error.is_some()
        || response
            .prompt_feedback
            .as_ref()
            .and_then(|v| v.get("blockReason"))
            .is_some_and(|v| v != "BLOCK_REASON_UNSPECIFIED")
        || response.candidates.len() != 1
    {
        return Err(FAILED);
    }
    let candidate = &response.candidates[0];
    if candidate.index == 0 && candidate.finish_reason == "MAX_TOKENS" {
        return Err(Error::OutputLimitReached(PROVIDER));
    }
    if candidate.index != 0
        || candidate.finish_reason != "STOP"
        || candidate.content["role"] != "model"
    {
        return Err(FAILED);
    }
    let mut ids: HashSet<&str> = history
        .iter()
        .filter(|v| v["role"] == "model")
        .flat_map(native_calls)
        .filter_map(|call| call["id"].as_str())
        .collect();
    let names = definitions
        .iter()
        .filter_map(|tool| tool["functionDeclarations"].as_array())
        .flatten()
        .filter_map(|declaration| declaration["name"].as_str().map(str::to_owned));
    let mut calls = tools::Calls::from_names(names);
    let mut text = String::new();
    let parts = candidate.content["parts"].as_array().ok_or(FAILED)?;
    for (index, part) in parts.iter().enumerate() {
        if !part.is_object()
            || part
                .get("thoughtSignature")
                .is_some_and(|v| !v.as_str().is_some_and(|s| !s.is_empty()))
            || part.get("thought").is_some_and(|v| !v.is_boolean())
        {
            return Err(UNSUPPORTED);
        }
        let thought = part["thought"].as_bool().unwrap_or(false);
        match (part.get("text"), part.get("functionCall")) {
            (Some(value), None) => {
                let value = value.as_str().ok_or(FAILED)?;
                if !thought {
                    text.push_str(value);
                }
            }
            (None, Some(value)) if !thought => {
                if value
                    .as_object()
                    .ok_or(FAILED)?
                    .keys()
                    .any(|key| !matches!(key.as_str(), "name" | "args" | "id"))
                {
                    return Err(UNSUPPORTED);
                }
                let mut call: tools::WireCall =
                    serde_json::from_value(value.clone()).map_err(|_| FAILED)?;
                if let Some(id) = value.get("id") {
                    let id = id.as_str().ok_or(FAILED)?;
                    // Reserve local handle namespace to prevent collisions across turns.
                    if id.starts_with(LOCAL_PREFIX) || !ids.insert(id) {
                        return Err(FAILED);
                    }
                } else {
                    call.id = Some(format!("{LOCAL_PREFIX}{}-{index}", history.len()));
                }
                calls.push(call).map_err(|_| FAILED)?;
            }
            _ => return Err(UNSUPPORTED),
        }
        // Unknown alternative data parts cannot be replayed as text or tools.
        if part.as_object().ok_or(FAILED)?.keys().any(|key| {
            !matches!(
                key.as_str(),
                "text" | "thought" | "thoughtSignature" | "functionCall"
            )
        }) {
            return Err(UNSUPPORTED);
        }
    }
    Ok(ToolTurn {
        text,
        calls: calls.into_calls(),
        usage: response.usage_metadata.as_ref().and_then(|usage| {
            (usage.prompt_token_count.is_some() || usage.candidates_token_count.is_some())
                .then_some(TokenUsage {
                    input_tokens: usage.prompt_token_count,
                    output_tokens: usage.candidates_token_count,
                })
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_core::ToolRequest;
    use inference_keel_test_support::{Exchange, assert_two_call_retry, run};

    fn tool() -> FunctionTool {
        FunctionTool {
            name: "find".into(),
            description: "Find value".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
            strict: false,
        }
    }
    fn call(id: Option<&str>, amount: u128) -> Value {
        let mut call = json!({"name":"find","args":{"amount":amount}});
        if let Some(id) = id {
            call["id"] = json!(id);
        }
        json!({"functionCall":call})
    }
    fn response(parts: Vec<Value>, stop: &str) -> String {
        json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":stop}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":4}}).to_string()
    }
    fn prompt() -> Value {
        json!({"role":"user","parts":[{"text":"prompt"}]})
    }
    fn exchange(contents: Vec<Value>, body: String) -> Exchange<'static> {
        Exchange::new("POST /v1beta/models/fixture:generateContent HTTP/1.1","application/json",body)
            .header("x-goog-api-key","synthetic-key")
            .json_fields(json!({"contents":contents,"tools":[{"functionDeclarations":[{"name":"find","description":"Find value","parametersJsonSchema":{"type":"object"}}]}]}))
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
            None,
        )
        .await
    }
    #[tokio::test]
    async fn native_ordered_results_keep_signatures_and_optional_provider_ids() {
        let mut first = call(Some("native-a"), 123456789012345678901234567890u128);
        first["thoughtSignature"] = json!("opaque-a");
        let parts = vec![
            json!({"text":"internal","thought":true,"thoughtSignature":"opaque-thought"}),
            json!({"text":"Checking"}),
            first,
            call(None, 2),
        ];
        let replay = vec![
            prompt(),
            json!({"role":"model","parts":parts}),
            json!({"role":"user","parts":[{"functionResponse":{"name":"find","id":"native-a","response":{"output":"A"}}},
                {"functionResponse":{"name":"find","response":{"output":"B"}}}]}),
        ];
        let fixtures = vec![
            exchange(vec![prompt()], response(parts, "STOP")),
            exchange(replay.clone(), response(vec![call(None, 3)], "MAX_TOKENS")),
            exchange(replay, response(vec![json!({"text":"Done"})], "STOP")),
        ];
        run(fixtures, |client, base| async move {
            let endpoint = format!("{base}/v1beta");
            let mut conv = start(&client, &endpoint).await.unwrap();
            let turn = conv.turn();
            assert_eq!(turn.text, "Checking");
            assert_eq!(turn.calls[0].call_id, "native-a");
            assert_eq!(turn.calls[1].call_id, "gemini-local-1-3");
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

    #[tokio::test]
    async fn malformed_terminal_and_unreplayable_parts_never_create_state() {
        let cases = [
            (
                response(vec![call(None, 1)], "MAX_TOKENS"),
                Error::OutputLimitReached(PROVIDER),
            ),
            // The limit may be reached before there is any content.
            (
                json!({"candidates":[{"finishReason":"MAX_TOKENS"}]}).to_string(),
                Error::OutputLimitReached(PROVIDER),
            ),
            (
                response(vec![call(Some("x"), 1), call(Some("x"), 2)], "STOP"),
                FAILED,
            ),
            (
                response(vec![call(Some("gemini-local-1-0"), 1)], "STOP"),
                FAILED,
            ),
            (
                response(
                    vec![json!({"functionCall":{"name":"find","args":[]}})],
                    "STOP",
                ),
                FAILED,
            ),
            (
                response(vec![json!({"functionCall":{"name":"unknown"}})], "STOP"),
                FAILED,
            ),
            (
                response(
                    vec![json!({"functionCall":{"name":"find","id":null}})],
                    "STOP",
                ),
                FAILED,
            ),
            (
                response(
                    vec![json!({"functionCall":{"name":"find"},"thoughtSignature":""})],
                    "STOP",
                ),
                UNSUPPORTED,
            ),
            (
                response(vec![json!({"inlineData":{"data":"opaque"}})], "STOP"),
                UNSUPPORTED,
            ),
            (
                response(
                    vec![json!({"functionCall":{"name":"find","partialArgs":[]}})],
                    "STOP",
                ),
                UNSUPPORTED,
            ),
            ("{invalid".into(), FAILED),
        ];
        for (body, expected) in cases {
            run(vec![exchange(vec![prompt()],body)],|client,base|async move{
                assert!(matches!(start(&client,&format!("{base}/v1beta")).await,Err(error) if error==expected));
            }).await;
        }
    }

    #[test]
    fn local_ids_are_not_reused_and_old_provider_ids_fail() {
        let definitions = GenerateContentProtocol::definitions(&[tool()]).unwrap();
        let current: Response =
            serde_json::from_str(&response(vec![call(None, 1)], "STOP")).unwrap();
        let history = vec![
            prompt(),
            json!({"role":"model","parts":[call(Some("old"),1),call(None,2)]}),
            json!({"role":"user","parts":[]}),
        ];
        assert_eq!(
            validate_response(&current, &definitions, &history)
                .unwrap()
                .calls[0]
                .call_id,
            "gemini-local-3-0"
        );
        let repeated: Response =
            serde_json::from_str(&response(vec![call(Some("old"), 2)], "STOP")).unwrap();
        assert_eq!(
            validate_response(&repeated, &definitions, &history),
            Err(FAILED)
        );
    }
}
