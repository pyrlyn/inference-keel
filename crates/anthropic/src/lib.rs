#![forbid(unsafe_code)]
use futures_util::{Stream, StreamExt, stream};
use reqwest::header::HeaderValue;
use serde::{Deserialize, Serialize};

use inference_keel_core::{Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage};

const PROVIDER: Provider = Provider::Anthropic;
const API_VERSION: &str = "2023-06-01";
// The effort guide documents output_config against this API version.
const EFFORT_API_VERSION: &str = "2026-10-21";
// The Messages API requires a limit. This initial text-only interface does not
// yet expose a caller-supplied max_tokens setting.
const MAX_OUTPUT_TOKENS: u32 = 1024;

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<serde_json::Value>,
    model: &'a str,
    messages: [Message<'a>; 1],
    max_tokens: u32,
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
) -> Result<EventStream, Error> {
    stream_chat_inner(http, endpoint, api_key, model, prompt, None).await
}

pub async fn stream_chat_with_effort(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
    metadata_endpoint: &str,
) -> Result<EventStream, Error> {
    let profile = model_efforts(http, metadata_endpoint, api_key, model).await?;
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
        ReasoningEffort::Named(value) => serde_json::json!({"effort": value}),
        _ => return Err(Error::InvalidReasoningEffort(PROVIDER)),
    };
    Ok(wire)
}

fn request<'a>(model: &'a str, prompt: &'a str, wire: Option<serde_json::Value>) -> Request<'a> {
    Request {
        output_config: wire,
        model,
        messages: [Message {
            role: "user",
            content: prompt,
        }],
        max_tokens: MAX_OUTPUT_TOKENS,
        stream: true,
    }
}

async fn stream_chat_inner(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    wire: Option<serde_json::Value>,
) -> Result<EventStream, Error> {
    let mut api_key = HeaderValue::from_str(api_key)
        .ok()
        .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(Error::RequestFailed(PROVIDER))?;
    api_key.set_sensitive(true);
    let response = http
        .post(endpoint)
        .header("x-api-key", api_key)
        .header(
            "anthropic-version",
            if wire.is_some() {
                EFFORT_API_VERSION
            } else {
                API_VERSION
            },
        )
        .header("accept", "text/event-stream")
        .json(&request(model, prompt, wire))
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;
    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    Ok(decode(inference_keel_http::events(response, PROVIDER)))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireEvent {
    MessageStart {
        message: StartedMessage,
    },
    ContentBlockStart {
        content_block: Block,
    },
    ContentBlockDelta {
        delta: Delta,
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
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Delta {
    TextDelta {
        text: String,
    },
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
    ended: bool,
    stop_reason: Option<String>,
    usage: Usage,
}

fn decode(events: impl Stream<Item = Result<String, Error>> + Send + 'static) -> EventStream {
    Box::pin(stream::try_unfold(
        (Box::pin(events), Cursor::default()),
        |(mut events, mut cursor)| async move {
            if cursor.ended {
                return Ok(None);
            }
            loop {
                let payload = events.next().await.ok_or(Error::StreamFailed(PROVIDER))??;
                let event: WireEvent =
                    serde_json::from_str(&payload).map_err(|_| Error::StreamFailed(PROVIDER))?;
                let output = match event {
                    WireEvent::Error => return Err(Error::StreamFailed(PROVIDER)),
                    WireEvent::MessageStart { message } if !cursor.started => {
                        cursor.started = true;
                        cursor.usage.update(message.usage.unwrap_or_default());
                        None
                    }
                    WireEvent::MessageStart { .. } => return Err(Error::StreamFailed(PROVIDER)),
                    WireEvent::Other => None,
                    _ if !cursor.started => return Err(Error::StreamFailed(PROVIDER)),
                    WireEvent::ContentBlockStart {
                        content_block: Block::Text { text },
                    }
                    | WireEvent::ContentBlockDelta {
                        delta: Delta::TextDelta { text },
                    } => (!text.is_empty()).then_some(StreamEvent::TextDelta(text)),
                    WireEvent::ContentBlockStart { .. } | WireEvent::ContentBlockDelta { .. } => {
                        None
                    }
                    WireEvent::MessageDelta { delta, usage } => {
                        if let Some(stop_reason) = delta.stop_reason {
                            cursor.stop_reason = Some(stop_reason);
                        }
                        cursor.usage.update(usage.unwrap_or_default());
                        None
                    }
                    WireEvent::MessageStop => {
                        // Do not pretend truncation, refusal, tool handoff, or an
                        // unknown future reason completed this text-only request.
                        if !matches!(
                            cursor.stop_reason.as_deref(),
                            Some("end_turn" | "stop_sequence")
                        ) {
                            return Err(Error::StreamFailed(PROVIDER));
                        }
                        cursor.ended = true;
                        match cursor.usage.normalized()? {
                            Some(usage) => Some(StreamEvent::Usage(usage)),
                            None => return Ok(None),
                        }
                    }
                };
                if let Some(output) = output {
                    return Ok(Some((output, (events, cursor))));
                }
            }
        },
    ))
}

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
                r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":1024}}"#,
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
            let events: Vec<_> = stream_chat(&http, &endpoint, "synthetic-key", "fixture-claude", "synthetic prompt")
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
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        let body =
            serde_json::to_value(request("fixture", "prompt", Some(actual.clone()))).unwrap();
        assert_eq!(body["output_config"], actual);
        assert!(
            serde_json::to_value(request("fixture", "prompt", None))
                .unwrap()
                .get("output_config")
                .is_none()
        );

        assert_eq!(actual, serde_json::json!({"effort": "high"}));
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
        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (line, headers, body) = read_request(&mut socket).await;
                assert_eq!(line, "GET /v1/models/fixture-claude HTTP/1.1");
                assert!(headers.contains("x-api-key: synthetic-key"));
                assert!(headers.contains("anthropic-version: 2026-10-21"));
                assert!(body.is_empty());
                respond(
                    &mut socket,
                    "application/json",
                    r#"{"capabilities":{"effort":{"supported":true,"high":{"supported":true}}}}"#,
                )
                .await;

                let (mut socket, _) = listener.accept().await.unwrap();
                let (line, headers, body) = read_request(&mut socket).await;
                assert_eq!(line, "POST /v1/messages HTTP/1.1");
                assert!(
                    headers
                        .to_ascii_lowercase()
                        .contains("anthropic-version: 2026-10-21")
                );
                let body = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                assert_eq!(body["output_config"], serde_json::json!({"effort":"high"}));
                respond(
                    &mut socket,
                    "text/event-stream",
                    r#"data: {"type":"message_start","message":{}}

data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"fixture"}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}

data: {"type":"message_stop"}

"#,
                )
                .await;
            });
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap();
            let events = stream_chat_with_effort(
                &client,
                &format!("{base}/v1/messages"),
                "synthetic-key",
                "fixture-claude",
                "prompt",
                &ReasoningEffort::Named("high".into()),
                &format!("{base}/v1/models"),
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
            assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
            server.await.unwrap();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn metadata_rejects_invalid_effort_before_generation() {
        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (line, _, _) = read_request(&mut socket).await;
                assert_eq!(line, "GET /v1/models/fixture-claude HTTP/1.1");
                respond(
                    &mut socket,
                    "application/json",
                    r#"{"capabilities":{"effort":{"supported":true,"low":{"supported":true}}}}"#,
                )
                .await;
                // Closing the listener prevents any generation call from succeeding.
            });
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap();
            let result = stream_chat_with_effort(
                &client,
                &format!("{base}/v1/messages"),
                "synthetic-key",
                "fixture-claude",
                "prompt",
                &ReasoningEffort::Named("high".into()),
                &format!("{base}/v1/models"),
            )
            .await;
            assert!(matches!(
                result,
                Err(Error::InvalidReasoningEffort(PROVIDER))
            ));
            server.await.unwrap();
        })
        .await
        .unwrap();
    }
}
