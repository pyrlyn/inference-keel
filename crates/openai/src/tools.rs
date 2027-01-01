use super::PROVIDER;
use inference_keel_core::{Error, FunctionCall, FunctionTool};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

pub(super) const MAX_CALLS: usize = inference_keel_http::MAX_FUNCTION_CALLS;
const MAX_ARGUMENT_BYTES: usize = inference_keel_http::MAX_FUNCTION_ARGUMENT_BYTES;
const FAILURE: Error = Error::StreamFailed(PROVIDER);

pub(super) fn definitions(tools: &[FunctionTool]) -> Result<Vec<Value>, Error> {
    Ok(tools
        .iter()
        .zip(inference_keel_http::function_schemas(tools)?)
        .map(|(tool, parameters)| {
            json!({"type":"function", "name":tool.name, "description":tool.description,
            "parameters":parameters, "strict":tool.strict})
        })
        .collect())
}

#[derive(Deserialize)]
pub(super) struct Item {
    #[serde(rename = "type")]
    pub kind: String,
    id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: Option<String>,
    status: Option<String>,
}

struct Pending {
    call: FunctionCall,
    arguments_done: bool,
    item_done: bool,
    /// The provider ended the call without valid arguments. The answer may have reached the output
    /// limit inside them, and only the terminal event tells that apart from a broken stream.
    malformed: bool,
}

#[derive(Default)]
pub(super) struct Calls {
    allowed: HashSet<String>,
    pending: BTreeMap<u64, Pending>,
}

impl Calls {
    pub fn new(tools: &[FunctionTool]) -> Self {
        Self {
            allowed: tools.iter().map(|tool| tool.name.clone()).collect(),
            pending: BTreeMap::new(),
        }
    }

    pub fn added(&mut self, index: Option<u64>, item: Item) -> Result<(), Error> {
        if item.kind != "function_call" {
            return Ok(());
        }
        let index = index.ok_or(FAILURE)?;
        let call = item.into_call()?;
        if !self.allowed.contains(&call.name)
            || self.pending.len() >= MAX_CALLS
            || self.pending.contains_key(&index)
            || self
                .pending
                .values()
                .any(|p| p.call.item_id == call.item_id || p.call.call_id == call.call_id)
        {
            return Err(FAILURE);
        }
        self.pending.insert(
            index,
            Pending {
                call,
                arguments_done: false,
                item_done: false,
                malformed: false,
            },
        );
        Ok(())
    }

    pub fn arguments(
        &mut self,
        index: Option<u64>,
        item_id: Option<&str>,
        value: Option<String>,
        done: bool,
    ) -> Result<(), Error> {
        let pending = self
            .pending
            .get_mut(&index.ok_or(FAILURE)?)
            .ok_or(FAILURE)?;
        if Some(pending.call.item_id.as_str()) != item_id
            || pending.arguments_done
            || pending.item_done
        {
            return Err(FAILURE);
        }
        let value = value.ok_or(FAILURE)?;
        if done {
            if pending.call.arguments_json != value {
                return Err(FAILURE);
            }
            pending.malformed = !json_object(&value);
            pending.arguments_done = true;
        } else {
            if pending
                .call
                .arguments_json
                .len()
                .saturating_add(value.len())
                > MAX_ARGUMENT_BYTES
            {
                return Err(FAILURE);
            }
            pending.call.arguments_json.push_str(&value);
        }
        Ok(())
    }

    pub fn done(&mut self, index: Option<u64>, item: Item) -> Result<(), Error> {
        if item.kind != "function_call" {
            if index.is_some_and(|i| self.pending.contains_key(&i)) {
                return Err(FAILURE);
            }
            return Ok(());
        }
        let incomplete = match item.status.as_deref() {
            None | Some("completed") => false,
            Some("incomplete") => true,
            Some(_) => return Err(FAILURE),
        };
        let pending = self
            .pending
            .get_mut(&index.ok_or(FAILURE)?)
            .ok_or(FAILURE)?;
        if incomplete && !pending.item_done {
            pending.malformed = true;
            pending.item_done = true;
            return Ok(());
        }
        if !pending.arguments_done || pending.item_done || pending.call != item.into_call()? {
            return Err(FAILURE);
        }
        pending.item_done = true;
        Ok(())
    }

    pub fn finish(&mut self, output: Option<Vec<Item>>) -> Result<Vec<FunctionCall>, Error> {
        if self.pending.values().any(|p| !p.item_done || p.malformed) {
            return Err(FAILURE);
        }
        // Verify the authoritative completed response's call items as well.
        if let Some(output) = output {
            let mut count = 0;
            for (index, item) in output.into_iter().enumerate() {
                if item.kind == "function_call" {
                    let pending = self.pending.get(&(index as u64)).ok_or(FAILURE)?;
                    if pending.call != item.into_call()? {
                        return Err(FAILURE);
                    }
                    count += 1;
                }
            }
            if count != self.pending.len() {
                return Err(FAILURE);
            }
        } else if !self.pending.is_empty() {
            return Err(FAILURE);
        }
        Ok(std::mem::take(&mut self.pending)
            .into_values()
            .map(|p| p.call)
            .collect())
    }
}

impl Item {
    pub(super) fn into_call(self) -> Result<FunctionCall, Error> {
        let required = |value: Option<String>| value.filter(|s| !s.is_empty()).ok_or(FAILURE);
        let arguments_json = self
            .arguments
            .filter(|s| s.len() <= MAX_ARGUMENT_BYTES)
            .ok_or(FAILURE)?;
        Ok(FunctionCall {
            call_id: required(self.call_id)?,
            item_id: required(self.id)?,
            name: required(self.name)?,
            arguments_json,
        })
    }
}

pub(super) fn json_object(value: &str) -> bool {
    serde_json::from_str::<Value>(value).is_ok_and(|v| v.is_object())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use inference_keel_core::{StreamEvent, ToolRequest};
    use inference_keel_test_support::{Exchange, run};

    fn definition() -> FunctionTool {
        FunctionTool {
            name: "lookup".into(),
            description: "Look up a value".into(),
            parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false}"#.into(),
            strict: true,
        }
    }

    fn item(index: u64, arguments: &str) -> Value {
        json!({"type":"function_call","id":format!("fc_{index}"),"call_id":format!("call_{index}"),
            "name":"lookup","arguments":arguments})
    }

    fn event(kind: &str, index: u64, content: Value) -> Value {
        let mut event = json!({"type":kind, "output_index":index, "item_id":format!("fc_{index}")});
        event
            .as_object_mut()
            .unwrap()
            .extend(content.as_object().unwrap().clone());
        event
    }

    fn added(index: u64) -> Value {
        event(
            "response.output_item.added",
            index,
            json!({"item":item(index, "")}),
        )
    }

    fn delta(index: u64, part: &str) -> Value {
        event(
            "response.function_call_arguments.delta",
            index,
            json!({"delta":part}),
        )
    }

    fn args_done(index: u64, full: &str) -> Value {
        event(
            "response.function_call_arguments.done",
            index,
            json!({"arguments":full}),
        )
    }

    fn done(index: u64, full: &str) -> Value {
        event(
            "response.output_item.done",
            index,
            json!({"item":item(index, full)}),
        )
    }

    fn complete(items: Vec<Value>) -> Value {
        json!({"type":"response.completed","response":{"status":"completed","output": items,
            "usage":{"input_tokens":9,"output_tokens":4}}})
    }

    async fn fixture(input: Vec<Value>) -> Vec<Result<StreamEvent, Error>> {
        let wire = input
            .into_iter()
            .map(|v| format!("data: {v}\n\n"))
            .collect::<String>();
        let tool = definition();
        let exchange = Exchange::new("POST /v1/responses HTTP/1.1", "text/event-stream", wire)
            .header("authorization", "Bearer synthetic-key")
            .json_fields(json!({"model":"fixture", "input":"prompt", "stream":true, "store":false,
                "tools":[{"type":"function","name":"lookup","description":tool.description,
                    "parameters":serde_json::from_str::<Value>(&tool.parameters_json).unwrap(),"strict":true}]}));
        run(vec![exchange], |client, base| async move {
            crate::stream_with_tools(
                &client,
                &format!("{base}/v1/responses"),
                "synthetic-key",
                ToolRequest {
                    model: "fixture",
                    prompt: "prompt",
                    tools: &[tool],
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
    async fn fragmented_interleaved_calls_use_call_ids_and_emit_only_after_completion() {
        let a = r#"{"q":"🦀"}"#;
        let b = r#"{"q":"other"}"#;
        let input = vec![
            added(0),
            added(1),
            delta(0, r#"{"q":"#),
            delta(1, b),
            args_done(1, b),
            done(1, b),
            delta(0, r#""🦀"}"#),
            args_done(0, a),
            done(0, a),
            complete(vec![item(0, a), item(1, b)]),
        ];
        let mut expected = [a, b]
            .into_iter()
            .enumerate()
            .map(|(i, arguments)| {
                Ok(StreamEvent::ToolCall(FunctionCall {
                    item_id: format!("fc_{i}"),
                    call_id: format!("call_{i}"),
                    name: "lookup".into(),
                    arguments_json: arguments.into(),
                }))
            })
            .collect::<Vec<_>>();
        expected.push(Ok(StreamEvent::Usage(inference_keel_core::TokenUsage {
            input_tokens: Some(9),
            output_tokens: Some(4),
        })));
        assert_eq!(fixture(input).await, expected);
    }

    #[tokio::test]
    async fn malformed_or_incomplete_calls_never_emit_a_proposal() {
        let a = r#"{"q":"value"}"#;
        let prefix = vec![added(0), delta(0, a), args_done(0, a), done(0, a)];
        for suffix in [
            vec![],
            vec![json!({"type":"response.failed"})],
            vec![complete(vec![])],
            vec![complete(vec![item(0, "{}")])],
        ] {
            let mut input = prefix.clone();
            input.extend(suffix);
            assert_eq!(fixture(input).await, [Err(FAILURE)]);
        }
        for input in [
            vec![delta(0, a)],
            vec![added(0), delta(1, a)],
            vec![added(0), added(0)],
            vec![added(0), delta(0, "[]"), args_done(0, "[]")],
            vec![added(0), delta(0, a), args_done(0, "{}")],
            vec![added(0), delta(0, a), done(0, a)],
            vec![
                added(0),
                delta(0, a),
                args_done(0, a),
                complete(vec![item(0, a)]),
            ],
            vec![event(
                "response.output_item.added",
                0,
                json!({"item":{"type":"function_call","name":"unauthorized","id":"fc_0","call_id":"call_0","arguments":""}}),
            )],
        ] {
            assert_eq!(fixture(input).await, [Err(FAILURE)]);
        }
    }

    #[tokio::test]
    async fn answer_that_reaches_the_limit_never_proposes_its_calls() {
        let part = r#"{"q":"va"#;
        let full = r#"{"q":"value"}"#;
        let mut cut = item(0, part);
        cut["status"] = json!("incomplete");
        let cut_done = event("response.output_item.done", 0, json!({"item":cut}));
        let calls = [
            // Cut inside the arguments, with every way the provider may end the call.
            vec![added(0), delta(0, part)],
            vec![added(0), delta(0, part), cut_done.clone()],
            vec![added(0), delta(0, part), args_done(0, part), cut_done],
            // Cut after a complete call: the answer may have had more of them.
            vec![added(0), delta(0, full), args_done(0, full), done(0, full)],
        ];
        for call in calls {
            let mut input = call.clone();
            input.push(
                json!({"type":"response.incomplete","response":{"status":"incomplete",
                "incomplete_details":{"reason":"max_output_tokens"},
                "usage":{"input_tokens":9,"output_tokens":4}}}),
            );
            assert_eq!(
                fixture(input).await,
                [
                    Ok(StreamEvent::Usage(inference_keel_core::TokenUsage {
                        input_tokens: Some(9),
                        output_tokens: Some(4),
                    })),
                    Err(Error::OutputLimitReached(PROVIDER)),
                ]
            );
        }
        // A response that claims to be complete does not make such calls valid.
        let mut unfinished = item(0, full);
        unfinished["status"] = json!("incomplete");
        for (arguments, last) in [("[]", item(0, "[]")), (full, unfinished)] {
            let input = vec![
                added(0),
                delta(0, arguments),
                args_done(0, arguments),
                event("response.output_item.done", 0, json!({"item":last})),
                complete(vec![item(0, arguments)]),
            ];
            assert_eq!(fixture(input).await, [Err(FAILURE)]);
        }
    }

    #[tokio::test]
    async fn text_only_success_and_items_before_calls_preserve_output_order() {
        let text = json!({"type":"response.output_text.delta","delta":"Working"});
        let usage = Ok(StreamEvent::Usage(inference_keel_core::TokenUsage {
            input_tokens: Some(9),
            output_tokens: Some(4),
        }));
        let message = json!({"type":"message","id":"msg_0","status":"completed"});
        assert_eq!(
            fixture(vec![text.clone(), complete(vec![message.clone()])]).await,
            [Ok(StreamEvent::TextDelta("Working".into())), usage.clone()]
        );
        let args = "{}";
        assert_eq!(
            fixture(vec![
                text,
                added(1),
                delta(1, args),
                args_done(1, args),
                done(1, args),
                complete(vec![message, item(1, args)])
            ])
            .await,
            [
                Ok(StreamEvent::TextDelta("Working".into())),
                Ok(StreamEvent::ToolCall(FunctionCall {
                    item_id: "fc_1".into(),
                    call_id: "call_1".into(),
                    name: "lookup".into(),
                    arguments_json: args.into(),
                })),
                usage,
            ]
        );
    }

    #[tokio::test]
    async fn missing_explicit_key_never_sends_http() {
        let result = crate::stream_with_tools(
            &reqwest::Client::new(),
            "http://127.0.0.1:1",
            "",
            ToolRequest {
                model: "fixture",
                prompt: "prompt",
                tools: &[definition()],
            },
            None,
        )
        .await;
        assert!(matches!(result, Err(Error::RequestFailed(PROVIDER))));
    }

    #[test]
    fn invalid_definitions_fail_before_request() {
        let tool = definition();
        assert_eq!(definitions(&[]), Err(Error::InvalidToolDefinition));
        assert_eq!(
            definitions(&[tool.clone(), tool.clone()]),
            Err(Error::InvalidToolDefinition)
        );
        for name in ["", "has spaces", "bad!"] {
            let mut invalid = tool.clone();
            invalid.name = name.into();
            assert_eq!(definitions(&[invalid]), Err(Error::InvalidToolDefinition));
        }
        let mut invalid = tool;
        invalid.parameters_json = "[]".into();
        assert_eq!(definitions(&[invalid]), Err(Error::InvalidToolDefinition));
    }
}
