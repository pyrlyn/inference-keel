//! Stateless, caller-driven function result continuation. No provider state or
//! credential is persisted; opaque replay data is private and never formatted.
use super::{PROVIDER, RawUsage, tools};
use inference_keel_core::{
    Capability, Error, FunctionCall, FunctionResult, TokenUsage, ToolRequest, ToolTurn,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

const LIMIT: usize = 4 * 1024 * 1024;
const FAILED: Error = Error::RequestFailed(PROVIDER);
const UNSUPPORTED: Error = Error::Unsupported {
    provider: PROVIDER,
    capability: Capability::ToolResults,
};

/// Local, in-memory conversation. No Debug, serde, raw-history accessor or
/// credential field: opaque reasoning data is only replayed to the provider.
pub struct Conversation {
    model: String,
    tools: Vec<Value>,
    history: Vec<Value>,
    turn: ToolTurn,
}

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    tools: &'a [Value],
    input: &'a [Value],
    store: bool,
    include: [&'static str; 1],
    stream: bool,
}

impl<'a> Request<'a> {
    fn new(model: &'a str, tools: &'a [Value], input: &'a [Value]) -> Self {
        Self {
            model,
            tools,
            input,
            store: false,
            include: ["reasoning.encrypted_content"],
            stream: false,
        }
    }
}

#[derive(Deserialize)]
struct Response {
    status: String,
    output: Vec<Value>,
    usage: Option<RawUsage>,
}

impl Conversation {
    /// Start a completed-turn (non-streaming) conversation.
    pub async fn start(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        input: ToolRequest<'_>,
    ) -> Result<Self, Error> {
        if input.prompt.trim().is_empty() {
            return Err(Error::EmptyPrompt);
        }
        if input.prompt.len() > LIMIT || input.model.len() > LIMIT {
            return Err(Error::ToolContextTooLarge);
        }
        let tool_bytes = input.tools.iter().fold(0usize, |sum, tool| {
            sum.saturating_add(tool.name.len())
                .saturating_add(tool.description.len())
                .saturating_add(tool.parameters_json.len())
        });
        if tool_bytes > LIMIT {
            return Err(Error::ToolContextTooLarge);
        }
        let tools = tools::definitions(input.tools)?;
        let history = vec![json!({"role":"user", "content":input.prompt})];
        let (history, turn) =
            request(http, endpoint, api_key, input.model, &tools, history).await?;
        Ok(Self {
            model: input.model.into(),
            tools,
            history,
            turn,
        })
    }

    /// Read the last successful turn, with no reasoning payloads.
    pub fn turn(&self) -> &ToolTurn {
        &self.turn
    }

    /// Submit exactly one result for each pending call. Commit local state
    /// only after a successful complete response, allowing caller-led retries.
    pub async fn submit(
        &mut self,
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        results: &[FunctionResult],
    ) -> Result<&ToolTurn, Error> {
        let ordered = ordered_results(&self.turn.calls, results)?;
        let mut history = self.history.clone();
        history.extend(ordered);
        let (history, turn) =
            request(http, endpoint, api_key, &self.model, &self.tools, history).await?;
        self.history = history;
        self.turn = turn;
        Ok(&self.turn)
    }
}

fn ordered_results(
    calls: &[FunctionCall],
    results: &[FunctionResult],
) -> Result<Vec<Value>, Error> {
    if calls.is_empty() || calls.len() != results.len() {
        return Err(Error::InvalidToolResults);
    }
    let mut total = 0usize;
    let mut seen = HashSet::new();
    for result in results {
        if !seen.insert(result.call_id.as_str()) {
            return Err(Error::InvalidToolResults);
        }
        total = total
            .saturating_add(result.output.len())
            .saturating_add(result.call_id.len());
        if total > LIMIT {
            return Err(Error::ToolContextTooLarge);
        }
    }
    calls
        .iter()
        .map(|call| {
            let result = results
                .iter()
                .find(|r| r.call_id == call.call_id)
                .ok_or(Error::InvalidToolResults)?;
            Ok(json!({"type":"function_call_output","call_id":call.call_id,"output":result.output}))
        })
        .collect()
}

fn bounded_json(value: &impl Serialize) -> Result<Vec<u8>, Error> {
    // Reject before growing the serialized buffer beyond the configured limit.
    struct Bounded(Vec<u8>);
    impl std::io::Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > LIMIT - self.0.len() {
                return Err(std::io::Error::other("context too large"));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut buffer = Bounded(Vec::new());
    serde_json::to_writer(&mut buffer, value).map_err(|_| Error::ToolContextTooLarge)?;
    Ok(buffer.0)
}

async fn request(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    tools: &[Value],
    mut history: Vec<Value>,
) -> Result<(Vec<Value>, ToolTurn), Error> {
    if api_key.trim().is_empty() {
        return Err(FAILED);
    }
    let body = bounded_json(&Request::new(model, tools, &history))?;
    let bytes = inference_keel_http::report_bytes(
        http.post(endpoint)
            .bearer_auth(api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body),
        PROVIDER,
    )
    .await?;
    let response: Response = serde_json::from_slice(&bytes).map_err(|_| FAILED)?;
    let turn = validate_response(&response, tools, &history)?;
    history.extend(response.output);
    // Bound retained context as well as transmitted bytes.
    bounded_json(&Request::new(model, tools, &history))?;
    Ok((history, turn))
}

fn validate_response(
    response: &Response,
    definitions: &[Value],
    history: &[Value],
) -> Result<ToolTurn, Error> {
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
    let usage = response.usage.as_ref().and_then(|usage| {
        (usage.input_tokens.is_some() || usage.output_tokens.is_some()).then_some(TokenUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
        })
    });
    Ok(ToolTurn { text, calls, usage })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_core::FunctionTool;
    use inference_keel_test_support::{Exchange, run};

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
            for invalid in [
                vec![],
                vec![result("a", "A")],
                vec![result("a", "A"), result("a", "B")],
                vec![result("a", "A"), result("unknown", "B")],
            ] {
                assert_eq!(
                    conversation
                        .submit(&client, &endpoint, "synthetic-key", &invalid)
                        .await,
                    Err(Error::InvalidToolResults)
                );
            }
            let valid = [result("b", "B"), result("a", "A")];
            assert_eq!(
                conversation
                    .submit(&client, &endpoint, "synthetic-key", &valid)
                    .await,
                Err(FAILED)
            );
            assert_eq!(conversation.turn(), &original);
            let final_turn = conversation
                .submit(&client, &endpoint, "synthetic-key", &valid)
                .await
                .unwrap();
            assert_eq!(final_turn.text, "Done");
            assert!(final_turn.calls.is_empty());
            assert_eq!(
                final_turn.usage,
                Some(TokenUsage {
                    input_tokens: Some(4),
                    output_tokens: Some(2)
                })
            );
            assert_eq!(
                conversation
                    .submit(&client, &endpoint, "synthetic-key", &valid)
                    .await,
                Err(Error::InvalidToolResults)
            );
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

    #[test]
    fn rejects_reused_call_ids_from_earlier_turns() {
        let history = vec![prompt(), call("a")];
        let definitions = tools::definitions(&[definition()]).unwrap();
        let duplicate = Response {
            status: "completed".into(),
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
