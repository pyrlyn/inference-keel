#![forbid(unsafe_code)]
//! Gemini Developer API GenerateContent adapter. See
//! https://ai.google.dev/api/generate-content and https://ai.google.dev/gemini-api/docs/api-key.
use futures_util::{Stream, StreamExt, stream};
use inference_keel_core::{Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage};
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
struct Part {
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
        .push(&format!("{model}:streamGenerateContent"));
    url.query_pairs_mut().append_pair("alt", "sse");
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
        .json(&request(prompt, wire))
        .send()
        .await
        .map_err(|_| REQUEST_FAILED)?;
    if !response.status().is_success() {
        return Err(REQUEST_FAILED);
    }
    Ok(decode(inference_keel_http::events(response, PROVIDER)))
}

#[derive(Default)]
struct State {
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

    fn finish(&self) -> Result<Option<StreamEvent>, Error> {
        if !self.stopped {
            return Err(STREAM_FAILED);
        }
        Ok(
            (self.input_tokens.is_some() || self.output_tokens.is_some()).then_some(
                StreamEvent::Usage(TokenUsage {
                    input_tokens: self.input_tokens,
                    output_tokens: self.output_tokens,
                }),
            ),
        )
    }
}

fn decode(source: impl Stream<Item = Result<String, Error>> + Send + 'static) -> EventStream {
    Box::pin(stream::try_unfold(
        (Box::pin(source), State::default(), VecDeque::new(), false),
        |(mut source, mut state, mut pending, finished)| async move {
            if finished {
                return Ok(None);
            }
            loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some((event, (source, state, pending, false))));
                }
                match source.next().await.transpose()? {
                    Some(payload) => pending = state.frame(&payload)?,
                    None => {
                        return Ok(state
                            .finish()?
                            .map(|event| (event, (source, state, pending, true))));
                    }
                }
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn fixture(payloads: &'static [&'static str]) -> Vec<Result<StreamEvent, Error>> {
        decode(stream::iter(payloads.iter().map(|s| Ok((*s).into()))))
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
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        let body = serde_json::to_value(request("prompt", Some(actual.clone()))).unwrap();
        assert_eq!(body["generationConfig"], actual);
        assert!(
            serde_json::to_value(request("prompt", None))
                .unwrap()
                .get("generationConfig")
                .is_none()
        );

        assert_eq!(
            actual,
            serde_json::json!({"thinkingConfig": {"thinkingLevel": "HIGH"}})
        );
        assert_eq!(
            effort_wire(&ReasoningEffort::Toggle(false)),
            Err(Error::InvalidReasoningEffort(PROVIDER))
        );
    }
}

#[cfg(test)]
mod effort_http_tests {
    use super::*;
    use futures_util::StreamExt;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        time::{Duration, timeout},
    };

    async fn read_request(socket: &mut TcpStream) -> (String, String, Vec<u8>) {
        let mut bytes = Vec::new();
        loop {
            if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                let headers = std::str::from_utf8(&bytes[..end]).unwrap().to_owned();
                let len = headers
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                if bytes.len() >= end + 4 + len {
                    return (
                        headers.lines().next().unwrap().into(),
                        headers,
                        bytes[end + 4..end + 4 + len].to_vec(),
                    );
                }
            }
            let mut buf = [0; 1024];
            let n = socket.read(&mut buf).await.unwrap();
            assert!(n > 0);
            bytes.extend_from_slice(&buf[..n]);
            assert!(bytes.len() < 16384);
        }
    }
    async fn respond(socket: &mut TcpStream, ctype: &str, body: &str) {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(header.as_bytes()).await.unwrap();
        socket.write_all(body.as_bytes()).await.unwrap();
        socket.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn explicit_effort_reaches_native_http_request_and_streams() {
        timeout(Duration::from_secs(5),async {
            let listener=TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base=format!("http://{}",listener.local_addr().unwrap());
            let server=tokio::spawn(async move {

                let (mut socket, _) = listener.accept().await.unwrap();
                let (line, headers, body) = read_request(&mut socket).await;
                assert_eq!(line,"POST /v1beta/models/gemini-3-flash-preview:streamGenerateContent?alt=sse HTTP/1.1");
                assert!(headers.to_ascii_lowercase().contains("x-goog-api-key: synthetic-key"));
                let body=serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                assert_eq!(body["generationConfig"],serde_json::json!({"thinkingConfig":{"thinkingLevel":"HIGH"}}));
                respond(&mut socket, "text/event-stream", r#"data: {"candidates":[{"content":{"parts":[{"text":"fixture"}]},"finishReason":"STOP"}]}

"#).await;
            });
            let client=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap();
            let events=stream_chat_with_effort(&client, &format!("{base}/v1beta"), "synthetic-key", "gemini-3-flash-preview", "prompt", &ReasoningEffort::Named("high".into())).await.unwrap().collect::<Vec<_>>().await;
            assert_eq!(events,[Ok(StreamEvent::TextDelta("fixture".into()))]);
            server.await.unwrap();
        }).await.unwrap();
    }
}
