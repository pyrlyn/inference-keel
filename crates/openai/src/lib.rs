#![forbid(unsafe_code)]
use futures_util::{Stream, StreamExt, stream};
use inference_keel_core::{
    Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage, ToolRequest,
};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

pub mod conversation;
mod tools;

const PROVIDER: Provider = Provider::OpenAi;

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<NonZeroU32>,
    model: &'a str,
    input: &'a str,
    stream: bool,
    store: bool,
}

#[derive(Deserialize)]
struct Envelope<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    delta: Option<String>,
    response: Option<CompletedResponse>,
    output_index: Option<u64>,
    item_id: Option<String>,
    item: Option<tools::Item>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct CompletedResponse {
    status: Option<String>,
    incomplete_details: Option<IncompleteDetails>,
    usage: Option<RawUsage>,
    output: Option<Vec<tools::Item>>,
}

#[derive(Deserialize)]
struct IncompleteDetails {
    reason: Option<String>,
}

/// OpenAI names the output limit and a full context window by the same reason.
fn reached_limit(details: Option<&IncompleteDetails>) -> bool {
    details.is_some_and(|details| details.reason.as_deref() == Some("max_output_tokens"))
}

#[derive(Deserialize)]
struct RawUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl RawUsage {
    fn normalized(&self) -> Option<TokenUsage> {
        (self.input_tokens.is_some() || self.output_tokens.is_some()).then_some(TokenUsage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
        })
    }
}

pub async fn stream_chat(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let request = request(model, prompt, None, max_output_tokens);
    send(http, endpoint, api_key, request, tools::Calls::default()).await
}

pub async fn stream_chat_with_effort(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let profile = reasoning_efforts(model);
    inference_keel_core::validate_reasoning_effort(PROVIDER, profile.as_ref(), effort)?;
    let wire = inference_keel_http::named_effort_json(PROVIDER, effort)?;
    let request = request(model, prompt, Some(wire), max_output_tokens);
    send(http, endpoint, api_key, request, tools::Calls::default()).await
}

fn request<'a>(
    model: &'a str,
    prompt: &'a str,
    wire: Option<serde_json::Value>,
    max_output_tokens: Option<NonZeroU32>,
) -> Request<'a> {
    Request {
        reasoning: wire,
        tools: None,
        max_output_tokens,
        model,
        input: prompt,
        stream: true,
        store: false,
    }
}

pub async fn stream_with_tools(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    input: ToolRequest<'_>,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    if input.prompt.trim().is_empty() {
        return Err(Error::EmptyPrompt);
    }
    let mut request = request(input.model, input.prompt, None, max_output_tokens);
    request.tools = Some(tools::definitions(input.tools)?);
    send(
        http,
        endpoint,
        api_key,
        request,
        tools::Calls::new(input.tools),
    )
    .await
}

async fn send(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    request: Request<'_>,
    calls: tools::Calls,
) -> Result<EventStream, Error> {
    if api_key.trim().is_empty() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    let response = http
        .post(endpoint)
        .bearer_auth(api_key)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&request)
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;

    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    Ok(decode_with_calls(
        inference_keel_http::events(response, PROVIDER),
        calls,
    ))
}

#[cfg(test)]
fn decode(source: impl Stream<Item = Result<String, Error>> + Send + 'static) -> EventStream {
    decode_with_calls(source, tools::Calls::default())
}

fn decode_with_calls(
    source: impl Stream<Item = Result<String, Error>> + Send + 'static,
    calls: tools::Calls,
) -> EventStream {
    Box::pin(stream::try_unfold(
        (
            Box::pin(source),
            calls,
            std::collections::VecDeque::new(),
            None::<Result<(), Error>>,
        ),
        |(mut source, mut calls, mut pending, mut end)| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some((event, (source, calls, pending, end))));
                }
                if let Some(end) = end {
                    return end.map(|()| None);
                }
                let failure = Error::StreamFailed(PROVIDER);
                let payload = source.next().await.ok_or(failure)??;
                let event: Envelope<'_> = serde_json::from_str(&payload).map_err(|_| failure)?;
                match event.kind {
                    "response.output_text.delta" => {
                        let delta = event.delta.ok_or(failure)?;
                        if !delta.is_empty() {
                            pending.push_back(StreamEvent::TextDelta(delta));
                        }
                    }
                    "response.output_item.added" => {
                        calls.added(event.output_index, event.item.ok_or(failure)?)?
                    }
                    "response.output_item.done" => {
                        calls.done(event.output_index, event.item.ok_or(failure)?)?
                    }
                    "response.function_call_arguments.delta" => calls.arguments(
                        event.output_index,
                        event.item_id.as_deref(),
                        event.delta,
                        false,
                    )?,
                    "response.function_call_arguments.done" => calls.arguments(
                        event.output_index,
                        event.item_id.as_deref(),
                        event.arguments,
                        true,
                    )?,
                    "response.completed" => {
                        let completed = event.response.ok_or(failure)?;
                        if completed
                            .status
                            .as_deref()
                            .is_some_and(|status| status != "completed")
                        {
                            return Err(failure);
                        }
                        let finished = calls.finish(completed.output)?;
                        pending.extend(finished.into_iter().map(StreamEvent::ToolCall));
                        let usage = completed.usage.and_then(|usage| usage.normalized());
                        pending.extend(usage.map(StreamEvent::Usage));
                        end = Some(Ok(()));
                    }
                    "response.incomplete" => {
                        let cut = event.response.ok_or(failure)?;
                        if !reached_limit(cut.incomplete_details.as_ref()) {
                            return Err(failure);
                        }
                        // No function call of a cut answer is proposed, not even a complete one.
                        let usage = cut.usage.and_then(|usage| usage.normalized());
                        pending.extend(usage.map(StreamEvent::Usage));
                        end = Some(Err(Error::OutputLimitReached(PROVIDER)));
                    }
                    "response.failed"
                    | "response.refusal.delta"
                    | "response.refusal.done"
                    | "error" => return Err(failure),
                    _ => {}
                }
            }
        },
    ))
}

#[cfg(feature = "account")]
pub mod account;

#[cfg(test)]
mod tests {
    use super::*;

    async fn output(fixtures: &[&str]) -> Vec<Result<StreamEvent, Error>> {
        let events: Vec<_> = fixtures.iter().map(|s| Ok(s.to_string())).collect();
        decode(stream::iter(events)).collect().await
    }

    #[tokio::test]
    async fn deltas_and_final_usage_are_separate() {
        assert_eq!(
            output(&[
                r#"{"type":"response.created"}"#,
                r#"{"type":"response.output_text.delta","delta":"A "}"#,
                r#"{"type":"response.output_text.delta","delta":"🦀"}"#,
                r#"{"type":"response.output_text.done","text":"A 🦀"}"#,
                r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":12,"output_tokens":2,"total_tokens":14}}}"#,
            ])
            .await,
            vec![
                Ok(StreamEvent::TextDelta("A ".into())),
                Ok(StreamEvent::TextDelta("🦀".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(12),
                    output_tokens: Some(2),
                })),
            ]
        );
    }

    #[tokio::test]
    async fn no_usage_is_not_zero_and_explicit_zero_is_preserved() {
        assert!(
            output(&[
                r#"{"type":"response.completed","response":{"status":"completed","usage":null}}"#
            ])
            .await
            .is_empty()
        );
        assert_eq!(
            output(&[r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":0}}}"#]).await,
            vec![Ok(StreamEvent::Usage(TokenUsage {
                input_tokens: Some(0),
                output_tokens: None,
            }))]
        );
    }

    #[tokio::test]
    async fn requires_a_completed_terminal_event() {
        assert_eq!(
            output(&[r#"{"type":"response.output_text.delta","delta":"partial"}"#]).await,
            vec![
                Ok(StreamEvent::TextDelta("partial".into())),
                Err(Error::StreamFailed(PROVIDER)),
            ]
        );
        for event in [
            r#"{"type":"response.failed","response":{"error":{"message":"private text"}}}"#,
            r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}"#,
            r#"{"type":"response.incomplete","response":{"incomplete_details":null}}"#,
            r#"{"type":"response.incomplete"}"#,
            r#"{"type":"error","message":"private text"}"#,
            r#"{"type":"response.refusal.delta","delta":"declined"}"#,
            r#"{"type":"response.refusal.done","refusal":"declined"}"#,
            r#"{"type":"response.completed","response":{"status":"failed"}}"#,
            r#"{"type":"response.completed","response":null}"#,
            r#"{"type":"response.output_text.delta"}"#,
            r#"{bad JSON}"#,
        ] {
            assert_eq!(
                output(&[event]).await,
                vec![Err(Error::StreamFailed(PROVIDER))]
            );
        }
    }

    #[tokio::test]
    async fn answer_that_reaches_the_limit_keeps_its_text_and_usage() {
        assert_eq!(
            output(&[
                r#"{"type":"response.output_text.delta","delta":"cut"}"#,
                r#"{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":12,"output_tokens":16}}}"#,
            ])
            .await,
            [
                Ok(StreamEvent::TextDelta("cut".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(12),
                    output_tokens: Some(16),
                })),
                Err(Error::OutputLimitReached(PROVIDER)),
            ]
        );
    }

    #[test]
    fn output_limit_uses_native_wire_shape() {
        use inference_keel_http::conversation::Protocol;
        for limit in [None, NonZeroU32::new(9000)] {
            let expected = limit.map(|limit| serde_json::json!(limit));
            let text = serde_json::to_value(request("fixture", "prompt", None, limit)).unwrap();
            assert_eq!(text.get("max_output_tokens"), expected.as_ref());
            let turn = conversation::ResponsesProtocol::body("fixture", &[], &[], limit).unwrap();
            let turn: serde_json::Value = serde_json::from_slice(&turn).unwrap();
            assert_eq!(turn.get("max_output_tokens"), expected.as_ref());
        }
    }

    #[test]
    fn native_responses_request_enables_stream_but_not_response_storage() {
        assert_eq!(
            serde_json::to_value(Request {
                reasoning: None,
                tools: None,
                max_output_tokens: None,
                model: "test-model",
                input: "synthetic prompt",
                stream: true,
                store: false,
            })
            .unwrap(),
            serde_json::json!({"model":"test-model","input":"synthetic prompt","stream":true,"store":false})
        );
    }
}

mod models;
pub use models::list_models;

mod effort;
pub use effort::reasoning_efforts;

#[cfg(test)]
mod effort_wire_tests {
    use super::*;
    use inference_keel_test_support::assert_optional_json_field;
    use serde_json::json;
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = inference_keel_http::named_effort_json(
            PROVIDER,
            &ReasoningEffort::Named("high".into()),
        )
        .unwrap();
        assert_eq!(actual, json!({"effort":"high"}));
        assert_optional_json_field("reasoning", actual, |wire| {
            request("fixture", "prompt", wire, None)
        });
        assert_eq!(
            inference_keel_http::named_effort_json(PROVIDER, &ReasoningEffort::Toggle(false)),
            Err(Error::InvalidReasoningEffort(PROVIDER))
        );
    }
}

#[cfg(test)]
mod effort_http_tests {
    use super::*;
    use inference_keel_test_support::{Exchange, run};
    use serde_json::json;
    #[tokio::test]
    async fn explicit_effort_reaches_native_http_request_and_streams() {
        let exchange = Exchange::new(
            "POST /v1/responses HTTP/1.1",
            "text/event-stream",
            r#"data: {"type":"response.output_text.delta","delta":"fixture"}

data: {"type":"response.completed","response":{"status":"completed"}}

"#,
        )
        .header("authorization", "Bearer synthetic-key")
        .json_fields(json!({"reasoning":{"effort":"high"}}));
        let events = run(vec![exchange], |client, base| async move {
            stream_chat_with_effort(
                &client,
                &format!("{base}/v1/responses"),
                "synthetic-key",
                "gpt-6.3-astra",
                "prompt",
                &ReasoningEffort::Named("high".into()),
                None,
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
        })
        .await;
        assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
    }
}
