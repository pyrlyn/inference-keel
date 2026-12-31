#![forbid(unsafe_code)]
use futures_util::{Stream, StreamExt, stream};
use reqwest::header::HeaderValue;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

use inference_keel_core::{
    Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage, ToolRequest,
};

pub mod conversation;
mod tools;

const PROVIDER: Provider = Provider::Anthropic;
const API_VERSION: &str = "2023-06-01";
// The effort guide documents output_config against this API version.
const EFFORT_API_VERSION: &str = "2026-10-21";
/// Sent when the caller sets no limit, because the Messages API requires one.
pub const DEFAULT_MAX_OUTPUT_TOKENS: NonZeroU32 = NonZeroU32::new(1024).unwrap();

/// Both mean a cut answer: the limit of the request, or the context window of the model.
fn reached_limit(stop_reason: &str) -> bool {
    matches!(stop_reason, "max_tokens" | "model_context_window_exceeded")
}

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    model: &'a str,
    messages: [Message<'a>; 1],
    max_tokens: NonZeroU32,
    stream: bool,
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: &'a str,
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
    send(http, endpoint, api_key, request, API_VERSION, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn stream_chat_with_effort(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
    metadata_endpoint: &str,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let profile = model_efforts(http, metadata_endpoint, api_key, model).await?;
    inference_keel_core::validate_reasoning_effort(PROVIDER, profile.as_ref(), effort)?;
    let wire = inference_keel_http::named_effort_json(PROVIDER, effort)?;
    let request = request(model, prompt, Some(wire), max_output_tokens);
    send(http, endpoint, api_key, request, EFFORT_API_VERSION, None).await
}

fn request<'a>(
    model: &'a str,
    prompt: &'a str,
    wire: Option<serde_json::Value>,
    max_output_tokens: Option<NonZeroU32>,
) -> Request<'a> {
    Request {
        output_config: wire,
        tools: None,
        model,
        messages: [Message {
            role: "user",
            content: prompt,
        }],
        max_tokens: max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
        stream: true,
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
    let mut req = request(input.model, input.prompt, None, max_output_tokens);
    req.tools = Some(tools::definitions(input.tools)?);
    send(
        http,
        endpoint,
        api_key,
        req,
        EFFORT_API_VERSION,
        Some(tools::Blocks::new(input.tools)),
    )
    .await
}

async fn send(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    request: Request<'_>,
    version: &str,
    blocks: Option<tools::Blocks>,
) -> Result<EventStream, Error> {
    let mut api_key = HeaderValue::from_str(api_key)
        .ok()
        .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(Error::RequestFailed(PROVIDER))?;
    api_key.set_sensitive(true);
    let response = http
        .post(endpoint)
        .header("x-api-key", api_key)
        .header("anthropic-version", version)
        .header("accept", "text/event-stream")
        .json(&request)
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;
    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    Ok(decode_inner(
        inference_keel_http::events(response, PROVIDER),
        blocks,
    ))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireEvent {
    MessageStart {
        message: StartedMessage,
    },
    ContentBlockStart {
        index: Option<u64>,
        content_block: Block,
    },
    ContentBlockDelta {
        index: Option<u64>,
        delta: Delta,
    },
    ContentBlockStop {
        index: Option<u64>,
    },
    MessageDelta {
        delta: MessageDelta,
        usage: Option<Usage>,
    },
    MessageStop,
    Error,
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct StartedMessage {
    usage: Option<Usage>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Delta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct MessageDelta {
    stop_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct Usage {
    input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl Usage {
    fn update(&mut self, latest: Self) {
        self.input_tokens = latest.input_tokens.or(self.input_tokens);
        self.cache_creation_input_tokens = latest
            .cache_creation_input_tokens
            .or(self.cache_creation_input_tokens);
        self.cache_read_input_tokens = latest
            .cache_read_input_tokens
            .or(self.cache_read_input_tokens);
        self.output_tokens = latest.output_tokens.or(self.output_tokens);
    }

    fn normalized(&self) -> Result<Option<TokenUsage>, Error> {
        // Claude's input_tokens excludes cache reads/writes. Missing cache
        // counters do not replace a missing input_tokens value.
        let input_tokens = self
            .input_tokens
            .map(|uncached| {
                uncached
                    .checked_add(self.cache_creation_input_tokens.unwrap_or(0))?
                    .checked_add(self.cache_read_input_tokens.unwrap_or(0))
            })
            .map(|sum| sum.ok_or(Error::StreamFailed(PROVIDER)))
            .transpose()?;
        Ok(
            (input_tokens.is_some() || self.output_tokens.is_some()).then_some(TokenUsage {
                input_tokens,
                output_tokens: self.output_tokens,
            }),
        )
    }
}

#[derive(Default)]
struct Cursor {
    started: bool,
    /// How the stream ends once the pending events are out.
    end: Option<Result<(), Error>>,
    stop_reason: Option<String>,
    usage: Usage,
    blocks: Option<tools::Blocks>,
    pending: std::collections::VecDeque<StreamEvent>,
}

#[cfg(test)]
fn decode(events: impl Stream<Item = Result<String, Error>> + Send + 'static) -> EventStream {
    decode_inner(events, None)
}

fn decode_inner(
    events: impl Stream<Item = Result<String, Error>> + Send + 'static,
    blocks: Option<tools::Blocks>,
) -> EventStream {
    Box::pin(stream::try_unfold(
        (
            Box::pin(events),
            Cursor {
                blocks,
                ..Cursor::default()
            },
        ),
        |(mut events, mut cursor)| async move {
            loop {
                if let Some(output) = cursor.pending.pop_front() {
                    return Ok(Some((output, (events, cursor))));
                }
                if let Some(end) = cursor.end {
                    return end.map(|()| None);
                }
                let failure = Error::StreamFailed(PROVIDER);
                let payload = events.next().await.ok_or(failure)??;
                let event: WireEvent = serde_json::from_str(&payload).map_err(|_| failure)?;
                let output = match event {
                    WireEvent::Error => return Err(failure),
                    WireEvent::MessageStart { message } if !cursor.started => {
                        cursor.started = true;
                        cursor.usage.update(message.usage.unwrap_or_default());
                        None
                    }
                    WireEvent::MessageStart { .. } => return Err(failure),
                    WireEvent::Other => None,
                    _ if !cursor.started => return Err(failure),
                    WireEvent::ContentBlockStart {
                        index,
                        content_block,
                    } => {
                        if let Some(blocks) = &mut cursor.blocks {
                            if cursor.stop_reason.is_some() {
                                return Err(failure);
                            }
                            blocks.start(index, &content_block)?;
                        } else if matches!(&content_block, Block::ToolUse { .. }) {
                            return Err(failure);
                        }
                        match content_block {
                            Block::Text { text } if !text.is_empty() => {
                                Some(StreamEvent::TextDelta(text))
                            }
                            _ => None,
                        }
                    }
                    WireEvent::ContentBlockDelta { index, delta } => {
                        if let Some(blocks) = &mut cursor.blocks {
                            if cursor.stop_reason.is_some() {
                                return Err(failure);
                            }
                            blocks.delta(index, &delta)?;
                        } else if matches!(&delta, Delta::InputJson { .. }) {
                            return Err(failure);
                        }
                        match delta {
                            Delta::Text { text } if !text.is_empty() => {
                                Some(StreamEvent::TextDelta(text))
                            }
                            _ => None,
                        }
                    }
                    WireEvent::ContentBlockStop { index } => {
                        if let Some(blocks) = &mut cursor.blocks {
                            if cursor.stop_reason.is_some() {
                                return Err(failure);
                            }
                            blocks.stop(index)?;
                        }
                        None
                    }
                    WireEvent::MessageDelta { delta, usage } => {
                        if let Some(stop_reason) = delta.stop_reason {
                            if cursor.blocks.is_some()
                                && cursor
                                    .stop_reason
                                    .as_ref()
                                    .is_some_and(|s| s != &stop_reason)
                            {
                                return Err(failure);
                            }
                            cursor.stop_reason = Some(stop_reason);
                        }
                        cursor.usage.update(usage.unwrap_or_default());
                        None
                    }
                    WireEvent::MessageStop => {
                        let mut end = Ok(());
                        if cursor.stop_reason.as_deref().is_some_and(reached_limit) {
                            // No tool call of a cut answer is proposed, not even a complete one.
                            end = Err(Error::OutputLimitReached(PROVIDER));
                        } else if let Some(blocks) = cursor.blocks.take() {
                            let calls = blocks.finish(cursor.stop_reason.as_deref())?;
                            cursor
                                .pending
                                .extend(calls.into_iter().map(StreamEvent::ToolCall));
                        } else if !matches!(
                            cursor.stop_reason.as_deref(),
                            Some("end_turn" | "stop_sequence")
                        ) {
                            return Err(failure);
                        }
                        cursor.end = Some(end);
                        if let Some(usage) = cursor.usage.normalized()? {
                            cursor.pending.push_back(StreamEvent::Usage(usage));
                        }
                        None
                    }
                };
                if let Some(output) = output {
                    cursor.pending.push_back(output);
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

    async fn fixture(payloads: &[&str]) -> Vec<Result<StreamEvent, Error>> {
        let payloads: Vec<_> = payloads.iter().map(|s| Ok((*s).to_owned())).collect();
        decode(stream::iter(payloads)).collect().await
    }

    const START: &str = r#"{"type":"message_start","message":{}}"#;
    const END_TURN: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#;
    const STOP: &str = r#"{"type":"message_stop"}"#;

    #[tokio::test]
    async fn cumulative_usage_preserves_input_and_includes_cache_tokens() {
        let output = fixture(&[
            r#"{"type":"message_start","message":{"usage":{"input_tokens":7,"cache_creation_input_tokens":3,"cache_read_input_tokens":12,"output_tokens":0}}}"#,
            r#"{"type":"content_block_start","content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":null},"usage":{"output_tokens":1}}"#,
            r#"{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hidden"}}"#,
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"!"}}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}"#,
            STOP,
        ]).await;
        assert_eq!(
            output,
            [
                Ok(StreamEvent::TextDelta("hello".into())),
                Ok(StreamEvent::TextDelta("!".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(22),
                    output_tokens: Some(2)
                })),
            ]
        );
    }

    #[tokio::test]
    async fn unknown_events_and_missing_usage_are_not_emitted() {
        assert!(
            fixture(&[r#"{"type":"future_event"}"#, START, END_TURN, STOP])
                .await
                .is_empty()
        );
        assert_eq!(
            fixture(&[START, r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":0}}"#, STOP]).await,
            [Ok(StreamEvent::Usage(TokenUsage { input_tokens: None, output_tokens: Some(0) }))],
        );
    }

    #[tokio::test]
    async fn errors_truncation_and_incomplete_stop_never_look_complete() {
        for payloads in [
            vec![START, END_TURN],
            vec![START, STOP],
            vec![
                START,
                r#"{"type":"error","error":{"message":"untrusted secret"}}"#,
            ],
            vec![
                START,
                r#"{"type":"message_delta","delta":{"stop_reason":"refusal"}}"#,
                STOP,
            ],
            vec![START, "{malformed}"],
        ] {
            assert_eq!(
                fixture(&payloads).await,
                [Err(Error::StreamFailed(PROVIDER))]
            );
        }
    }

    #[tokio::test]
    async fn answer_that_reaches_the_limit_keeps_its_text_and_usage() {
        for reason in ["max_tokens", "model_context_window_exceeded"] {
            let stopped = format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":"{reason}"}},"usage":{{"output_tokens":1024}}}}"#
            );
            let text =
                r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"cut"}}"#;
            assert_eq!(
                fixture(&[START, text, &stopped, STOP]).await,
                [
                    Ok(StreamEvent::TextDelta("cut".into())),
                    Ok(StreamEvent::Usage(TokenUsage {
                        input_tokens: None,
                        output_tokens: Some(1024)
                    })),
                    Err(Error::OutputLimitReached(PROVIDER)),
                ]
            );
            // A stream that breaks off before its terminal event is still a failed stream.
            assert_eq!(
                fixture(&[START, &stopped]).await,
                [Err(Error::StreamFailed(PROVIDER))]
            );
        }
    }

    #[test]
    fn output_limit_uses_native_wire_shape() {
        use inference_keel_http::conversation::Protocol;
        for (limit, expected) in [(None, 1024), (NonZeroU32::new(9000), 9000)] {
            let text = serde_json::to_value(request("fixture", "prompt", None, limit)).unwrap();
            assert_eq!(text["max_tokens"], expected);
            let turn = conversation::MessagesProtocol::body("fixture", &[], &[], limit).unwrap();
            let turn: serde_json::Value = serde_json::from_slice(&turn).unwrap();
            assert_eq!(turn["max_tokens"], expected);
        }
    }

    #[tokio::test]
    async fn loopback_checks_messages_wire_and_streaming() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
            time::{Duration, timeout},
        };
        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}/v1/messages", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0; 1024];
                    let n = socket.read(&mut chunk).await.unwrap();
                    assert!(n > 0, "fixture request should not close early");
                    request.extend_from_slice(&chunk[..n]);
                    let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") else {
                        continue;
                    };
                    let headers = std::str::from_utf8(&request[..end]).unwrap();
                    let len = headers
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length").then(|| value.trim().parse::<usize>().unwrap())
                        }).unwrap();
                    if request.len() < end + 4 + len {
                        continue;
                    }
                    assert!(headers.starts_with("POST /v1/messages HTTP/1.1"));
                    for header in [
                        "x-api-key: synthetic-key",
                        "anthropic-version: 2023-06-01",
                        "accept: text/event-stream",
                    ] {
                        assert!(headers.lines().any(|line| line.eq_ignore_ascii_case(header)));
                    }
                    let body = serde_json::from_slice::<serde_json::Value>(&request[end + 4..end + 4 + len]).unwrap();
                    assert_eq!(body, serde_json::json!({
                        "model": "fixture-claude",
                        "messages": [{"role": "user", "content": "synthetic prompt"}],
                        "max_tokens": 1024,
                        "stream": true
                    }));
                    break;
                }
                let payload = format!(
                    "data: {START}\n\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"fixture\"}}}}\n\ndata: {END_TURN}\n\ndata: {STOP}\n\n",
                );
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len(),
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            });
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let events: Vec<_> = stream_chat(&http, &endpoint, "synthetic-key", "fixture-claude", "synthetic prompt", None)
                .await.unwrap().collect().await;
            server.await.unwrap();
            assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
        }).await.unwrap();
    }
}

mod models;
pub use models::list_models;

mod effort;
pub use effort::model_efforts;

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
        assert_optional_json_field("output_config", actual, |wire| {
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
    fn model_metadata(body: &'static str) -> Exchange<'static> {
        Exchange::new(
            "GET /v1/models/fixture-claude HTTP/1.1",
            "application/json",
            body,
        )
        .header("x-api-key", "synthetic-key")
        .header("anthropic-version", "2026-10-21")
    }
    async fn selected(client: &reqwest::Client, base: &str) -> Result<EventStream, Error> {
        stream_chat_with_effort(
            client,
            &format!("{base}/v1/messages"),
            "synthetic-key",
            "fixture-claude",
            "prompt",
            &ReasoningEffort::Named("high".into()),
            &format!("{base}/v1/models"),
            None,
        )
        .await
    }
    #[tokio::test]
    async fn explicit_effort_reaches_native_http_request_and_streams() {
        let metadata = model_metadata(
            r#"{"capabilities":{"effort":{"supported":true,"high":{"supported":true}}}}"#,
        );
        let exchange = Exchange::new(
            "POST /v1/messages HTTP/1.1",
            "text/event-stream",
            r#"data: {"type":"message_start","message":{}}

data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"fixture"}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}

data: {"type":"message_stop"}

"#,
        )
        .header("anthropic-version", "2026-10-21")
        .json_fields(json!({"output_config":{"effort":"high"}}));
        let events = run(vec![metadata, exchange], |client, base| async move {
            selected(&client, &base)
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await
        })
        .await;
        assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
    }
    #[tokio::test]
    async fn metadata_rejects_invalid_effort_before_generation() {
        let metadata = model_metadata(
            r#"{"capabilities":{"effort":{"supported":true,"low":{"supported":true}}}}"#,
        );
        let result = run(vec![metadata], |client, base| async move {
            selected(&client, &base).await
        })
        .await;
        assert!(matches!(
            result,
            Err(Error::InvalidReasoningEffort(PROVIDER))
        ));
    }
}
