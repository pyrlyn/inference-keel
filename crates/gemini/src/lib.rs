#![forbid(unsafe_code)]
//! Gemini Developer API GenerateContent adapter. See
//! https://ai.google.dev/api/generate-content and https://ai.google.dev/gemini-api/docs/api-key.
use futures_util::{Stream, StreamExt, stream};
use inference_keel_core::{
    Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage, ToolRequest,
};
use reqwest::{Client, Url, header::HeaderValue};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const PROVIDER: Provider = Provider::Gemini;
const REQUEST_FAILED: Error = Error::RequestFailed(PROVIDER);
const STREAM_FAILED: Error = Error::StreamFailed(PROVIDER);

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none", rename = "generationConfig")]
    generation_config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<[serde_json::Value; 1]>,
    contents: [Input<'a>; 1],
}

#[derive(Serialize)]
struct Input<'a> {
    role: &'static str,
    parts: [InputPart<'a>; 1],
}

#[derive(Serialize)]
struct InputPart<'a> {
    text: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Frame {
    #[serde(default)]
    candidates: Vec<Candidate>,
    prompt_feedback: Option<PromptFeedback>,
    usage_metadata: Option<Usage>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptFeedback {
    block_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    #[serde(default)]
    index: usize,
    content: Option<Content>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Content {
    #[serde(default)]
    parts: Vec<Part>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Part {
    function_call: Option<tools::WireCall>,
    text: Option<String>,
    #[serde(default)]
    thought: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Usage {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
}

/// Base URL includes the API version path, e.g.
/// `https://generativelanguage.googleapis.com/v1beta`, but not `/models`.
fn chat_url(endpoint: &str, model: &str) -> Result<Url, Error> {
    content_url(endpoint, model, true)
}

fn content_url(endpoint: &str, model: &str, streaming: bool) -> Result<Url, Error> {
    // Model names are unqualified here. Do not let a model string change the API resource.
    if model.is_empty()
        || model == "."
        || model == ".."
        || !model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(REQUEST_FAILED);
    }
    let mut url = Url::parse(endpoint).map_err(|_| REQUEST_FAILED)?;
    let loopback_http = url.scheme() == "http"
        && matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if (url.scheme() != "https" && !loopback_http)
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(REQUEST_FAILED);
    }
    url.path_segments_mut()
        .map_err(|_| REQUEST_FAILED)?
        .pop_if_empty()
        .push("models")
        .push(&format!(
            "{model}:{}",
            if streaming {
                "streamGenerateContent"
            } else {
                "generateContent"
            }
        ));
    if streaming {
        url.query_pairs_mut().append_pair("alt", "sse");
    }
    Ok(url)
}

pub async fn stream_chat(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
) -> Result<EventStream, Error> {
    stream_chat_inner(http, endpoint, api_key, model, prompt, None).await
}

pub async fn stream_chat_with_effort(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
) -> Result<EventStream, Error> {
    let profile = reasoning_efforts(model);
    inference_keel_core::validate_reasoning_effort(PROVIDER, profile.as_ref(), effort)?;
    stream_chat_inner(
        http,
        endpoint,
        api_key,
        model,
        prompt,
        Some(effort_wire(effort)?),
    )
    .await
}

fn effort_wire(effort: &ReasoningEffort) -> Result<serde_json::Value, Error> {
    let wire = match effort {
        ReasoningEffort::Named(value) => {
            serde_json::json!({"thinkingConfig": {"thinkingLevel": value.to_ascii_uppercase()}})
        }
        _ => return Err(Error::InvalidReasoningEffort(PROVIDER)),
    };
    Ok(wire)
}

fn request<'a>(prompt: &'a str, wire: Option<serde_json::Value>) -> Request<'a> {
    Request {
        generation_config: wire,
        tools: None,
        contents: [Input {
            role: "user",
            parts: [InputPart { text: prompt }],
        }],
    }
}

async fn stream_chat_inner(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    wire: Option<serde_json::Value>,
) -> Result<EventStream, Error> {
    send(
        http,
        endpoint,
        api_key,
        model,
        request(prompt, wire),
        State::default(),
    )
    .await
}

pub async fn stream_with_tools(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    input: ToolRequest<'_>,
) -> Result<EventStream, Error> {
    let mut body = request(input.prompt, None);
    body.tools = Some([tools::definitions(input.tools)?]);
    let state = State {
        calls: Some(tools::Calls::new(input.tools)),
        ..State::default()
    };
    send(http, endpoint, api_key, input.model, body, state).await
}

async fn send(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    body: Request<'_>,
    state: State,
) -> Result<EventStream, Error> {
    let url = chat_url(endpoint, model)?;
    let mut key = HeaderValue::from_str(api_key).map_err(|_| REQUEST_FAILED)?;
    if key.is_empty() {
        return Err(REQUEST_FAILED);
    }
    key.set_sensitive(true);
    let response = http
        .post(url)
        .header("x-goog-api-key", key)
        .header("accept", "text/event-stream")
        .json(&body)
        .send()
        .await
        .map_err(|_| REQUEST_FAILED)?;
    if !response.status().is_success() {
        return Err(REQUEST_FAILED);
    }
    Ok(decode(
        inference_keel_http::events(response, PROVIDER),
        state,
    ))
}

#[derive(Default)]
struct State {
    calls: Option<tools::Calls>,
    stopped: bool,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl State {
    fn frame(&mut self, payload: &str) -> Result<VecDeque<StreamEvent>, Error> {
        let frame: Frame = serde_json::from_str(payload).map_err(|_| STREAM_FAILED)?;
        if frame.error.is_some()
            || frame
                .prompt_feedback
                .and_then(|feedback| feedback.block_reason)
                .is_some_and(|reason| reason != "BLOCK_REASON_UNSPECIFIED")
        {
            return Err(STREAM_FAILED);
        }
        let mut events = VecDeque::new();
        for candidate in frame.candidates {
            // Request uses the API default of one candidate. Never mix multiple candidates.
            if candidate.index != 0 {
                return Err(STREAM_FAILED);
            }
            let stop = match candidate.finish_reason.as_deref() {
                None | Some("FINISH_REASON_UNSPECIFIED") => false,
                Some("STOP") => true,
                // MAX_TOKENS is a truncated result; safety and other stops are not success.
                Some(_) => return Err(STREAM_FAILED),
            };
            for part in candidate
                .content
                .into_iter()
                .flat_map(|content| content.parts)
            {
                if let Some(call) = part.function_call {
                    if self.stopped || part.text.is_some() || part.thought {
                        return Err(STREAM_FAILED);
                    }
                    self.calls.as_mut().ok_or(STREAM_FAILED)?.push(call)?;
                }
                if let Some(text) = part.text.filter(|s| !s.is_empty() && !part.thought) {
                    if self.stopped {
                        return Err(STREAM_FAILED);
                    }
                    events.push_back(StreamEvent::TextDelta(text));
                }
            }
            self.stopped |= stop;
        }
        if let Some(usage) = frame.usage_metadata {
            // Last reported values per field, never sum stream snapshots. Thinking tokens
            // and billed totals are distinct from generated candidate-token counts.
            self.input_tokens = usage.prompt_token_count.or(self.input_tokens);
            self.output_tokens = usage.candidates_token_count.or(self.output_tokens);
        }
        Ok(events)
    }

    fn finish(&mut self) -> Result<VecDeque<StreamEvent>, Error> {
        if !self.stopped {
            return Err(STREAM_FAILED);
        }
        let mut events = match self.calls.take() {
            Some(calls) => calls.finish(),
            None => VecDeque::new(),
        };
        if self.input_tokens.is_some() || self.output_tokens.is_some() {
            events.push_back(StreamEvent::Usage(TokenUsage {
                input_tokens: self.input_tokens,
                output_tokens: self.output_tokens,
            }));
        }
        Ok(events)
    }
}

fn decode(
    source: impl Stream<Item = Result<String, Error>> + Send + 'static,
    state: State,
) -> EventStream {
    Box::pin(stream::try_unfold(
        (Box::pin(source), state, VecDeque::new(), false),
        |(mut source, mut state, mut pending, mut finished)| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some((event, (source, state, pending, finished))));
                }
                if finished {
                    return Ok(None);
                }
                match source.next().await.transpose()? {
                    Some(payload) => pending = state.frame(&payload)?,
                    None => {
                        pending = state.finish()?;
                        finished = true;
                    }
                }
            }
        },
    ))
}

pub mod conversation;
mod tools;

#[cfg(test)]
mod tests {
    use super::*;

    async fn fixture(payloads: &'static [&'static str]) -> Vec<Result<StreamEvent, Error>> {
        decode(
            stream::iter(payloads.iter().map(|s| Ok((*s).into()))),
            State::default(),
        )
        .collect()
        .await
    }

    #[test]
    fn model_is_one_path_segment_and_credentials_are_not_part_of_url() {
        assert_eq!(
            chat_url(
                "https://generativelanguage.googleapis.com/v1beta/",
                "gemini-test"
            )
            .unwrap()
            .as_str(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:streamGenerateContent?alt=sse"
        );
        for model in ["../bad", "models/foo", "foo?x=1", "%2f", "bad:method", "."] {
            assert!(chat_url("https://example.test/v1beta", model).is_err());
        }
        assert!(chat_url("https://secret@example.test/v1beta", "foo").is_err());
        assert!(chat_url("http://example.test/v1beta", "foo").is_err());
        assert!(chat_url("http://127.0.0.1:1234/v1beta", "foo").is_ok());
    }

    #[tokio::test]
    async fn stops_then_reads_trailing_usage_without_summing_or_showing_thoughts() {
        let actual = fixture(&[
            r#"{"candidates":[{"content":{"parts":[{"text":"internal summary","thought":true},{"text":"hi "}]}}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":1}}"#,
            r#"{"candidates":[{"content":{"parts":[{"text":"there"}]},"finishReason":"STOP"}]}"#,
            r#"{"usageMetadata":{"candidatesTokenCount":2,"thoughtsTokenCount":10,"totalTokenCount":21}}"#,
        ])
        .await;
        assert_eq!(
            actual,
            [
                Ok(StreamEvent::TextDelta("hi ".into())),
                Ok(StreamEvent::TextDelta("there".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(9),
                    output_tokens: Some(2)
                })),
            ]
        );
    }

    #[tokio::test]
    async fn trailing_empty_candidate_keeps_text_and_usage() {
        assert_eq!(
            fixture(&[
                r#"{"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}]}"#,
                r#"{"candidates":[{"content":{"parts":[]}}],"usageMetadata":{"candidatesTokenCount":2}}"#,
            ]).await,
            [Ok(StreamEvent::TextDelta("hi".into())), Ok(StreamEvent::Usage(TokenUsage {input_tokens:None,output_tokens:Some(2)}))]
        );
    }

    #[tokio::test]
    async fn absent_usage_is_not_zero() {
        assert!(
            fixture(&[r#"{"candidates":[{"finishReason":"STOP"}]}"#])
                .await
                .is_empty()
        );
        assert_eq!(
            fixture(&[r#"{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"candidatesTokenCount":0}}"#]).await,
            [Ok(StreamEvent::Usage(TokenUsage { input_tokens: None, output_tokens: Some(0) }))]
        );
    }

    #[tokio::test]
    async fn tests_blocked_truncated_and_error_payloads_without_leaking_raw_fields() {
        for invalid in [
            &[r#"{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"redact"}}"#][..],
            &[
                r#"{"candidates":[{"finishReason":"SAFETY","content":{"parts":[{"text":"not emitted"}]}}]}"#,
            ][..],
            &[r#"{"candidates":[{"finishReason":"MAX_TOKENS"}]}"#][..],
            &[r#"{"error":{"message":"redact"}}"#][..],
            &["[DONE]"][..],
            &[][..],
        ] {
            assert_eq!(fixture(invalid).await, [Err(STREAM_FAILED)]);
        }
        assert_eq!(
            fixture(&[r#"{"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}"#]).await,
            [
                Ok(StreamEvent::TextDelta("partial".into())),
                Err(STREAM_FAILED)
            ]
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
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        assert_eq!(actual, json!({"thinkingConfig":{"thinkingLevel":"HIGH"}}));
        assert_optional_json_field("generationConfig", actual, |wire| request("prompt", wire));
        assert_eq!(
            effort_wire(&ReasoningEffort::Toggle(false)),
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
        let exchange=Exchange::new("POST /v1beta/models/gemini-3-flash-preview:streamGenerateContent?alt=sse HTTP/1.1","text/event-stream",r#"data: {"candidates":[{"content":{"parts":[{"text":"fixture"}]},"finishReason":"STOP"}]}

"#).header("x-goog-api-key","synthetic-key").json_fields(json!({"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}));
        let events = run(vec![exchange], |client, base| async move {
            stream_chat_with_effort(
                &client,
                &format!("{base}/v1beta"),
                "synthetic-key",
                "gemini-3-flash-preview",
                "prompt",
                &ReasoningEffort::Named("high".into()),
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
