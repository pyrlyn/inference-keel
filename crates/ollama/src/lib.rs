#![forbid(unsafe_code)]
use futures_util::{StreamExt, TryStreamExt, stream};
use inference_keel_core::{Error, EventStream, Provider, StreamEvent, TokenUsage};
use serde::{Deserialize, Serialize};
use std::{io, time::Duration};
use tokio_util::{
    codec::{FramedRead, LinesCodec},
    io::StreamReader,
};

const PROVIDER: Provider = Provider::Ollama;
const MAX_LINE_BYTES: usize = 1024 * 1024;

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<serde_json::Value>,
    model: &'a str,
    stream: bool,
    messages: [Message<'a>; 1],
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Deserialize)]
struct Frame {
    done: Option<bool>,
    message: Option<OutputMessage>,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OutputMessage {
    content: String,
}

pub fn client() -> Result<reqwest::Client, Error> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(120))
        .build()
        .map_err(|_| Error::InitializationFailed)
}

pub async fn stream_chat(
    http: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
) -> Result<EventStream, Error> {
    stream_chat_inner(http, endpoint, model, prompt, None).await
}

pub async fn stream_chat_with_effort(
    http: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
    metadata_endpoint: &str,
) -> Result<EventStream, Error> {
    let profile = reasoning_efforts(http, metadata_endpoint, model).await?;
    inference_keel_core::validate_reasoning_effort(PROVIDER, profile.as_ref(), effort)?;
    stream_chat_inner(http, endpoint, model, prompt, Some(effort_wire(effort)?)).await
}

fn effort_wire(effort: &ReasoningEffort) -> Result<serde_json::Value, Error> {
    let wire = match effort {
        ReasoningEffort::Named(value) => serde_json::json!(value),
        ReasoningEffort::Toggle(value) => serde_json::json!(value),
        _ => return Err(Error::InvalidReasoningEffort(PROVIDER)),
    };
    Ok(wire)
}

fn request<'a>(model: &'a str, prompt: &'a str, wire: Option<serde_json::Value>) -> Request<'a> {
    Request {
        think: wire,
        model,
        stream: true,
        messages: [Message {
            role: "user",
            content: prompt,
        }],
    }
}

async fn stream_chat_inner(
    http: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
    wire: Option<serde_json::Value>,
) -> Result<EventStream, Error> {
    let response = http
        .post(endpoint)
        .json(&request(model, prompt, wire))
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;
    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    let body = response.bytes_stream().map_err(io::Error::other);
    let lines = FramedRead::new(
        StreamReader::new(body),
        LinesCodec::new_with_max_length(MAX_LINE_BYTES),
    );
    let frames = stream::try_unfold(
        (lines, false, None),
        |(mut lines, complete, pending)| async move {
            if let Some(pending) = pending {
                return Ok(Some((pending, (lines, complete, None))));
            }
            if complete {
                return Ok(None);
            }
            loop {
                let line = lines
                    .next()
                    .await
                    .transpose()
                    .map_err(|_| Error::StreamFailed(PROVIDER))?
                    .ok_or(Error::StreamFailed(PROVIDER))?;
                if line.is_empty() {
                    continue;
                }
                let frame: Frame =
                    serde_json::from_str(&line).map_err(|_| Error::StreamFailed(PROVIDER))?;
                if frame.error.is_some() {
                    return Err(Error::StreamFailed(PROVIDER));
                }
                let done = frame.done.ok_or(Error::StreamFailed(PROVIDER))?;
                let text = frame
                    .message
                    .map(|m| m.content)
                    .filter(|s| !s.is_empty())
                    .map(StreamEvent::TextDelta);
                if done {
                    let usage = (frame.prompt_eval_count.is_some() || frame.eval_count.is_some())
                        .then_some(StreamEvent::Usage(TokenUsage {
                            input_tokens: frame.prompt_eval_count,
                            output_tokens: frame.eval_count,
                        }));
                    return Ok(match (text, usage) {
                        (Some(text), pending) => Some((text, (lines, true, pending))),
                        (None, Some(usage)) => Some((usage, (lines, true, None))),
                        (None, None) => None,
                    });
                }
                if let Some(text) = text {
                    return Ok(Some((text, (lines, false, None))));
                }
            }
        },
    );
    Ok(Box::pin(frames))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    async fn simulate(chunks: &[&'static str]) -> Vec<Result<StreamEvent, Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fixture");
        let endpoint = format!("http://{}/api/chat", listener.local_addr().unwrap());
        let chunks = chunks.to_vec();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            loop {
                let mut part = [0; 1024];
                let n = socket.read(&mut part).await.unwrap();
                assert!(n > 0);
                request.extend_from_slice(&part[..n]);
                let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n")
                else {
                    continue;
                };
                let headers = std::str::from_utf8(&request[..header_end]).unwrap();
                assert!(headers.starts_with("POST /api/chat HTTP/1.1"));
                assert!(!headers.to_ascii_lowercase().contains("\nauthorization:"));
                let len: usize = headers
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|value| value.trim().parse().unwrap())
                    })
                    .unwrap();
                if request.len() >= header_end + 4 + len {
                    let body: serde_json::Value =
                        serde_json::from_slice(&request[header_end + 4..header_end + 4 + len])
                            .unwrap();
                    assert_eq!(body["model"], "gpt-local:latest");
                    assert_eq!(body["messages"][0]["content"], "synthetic prompt");
                    assert_eq!(body["stream"], true);
                    break;
                }
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await.unwrap();
            for chunk in chunks {
                let wire = format!("{:x}\r\n{chunk}\r\n", chunk.len());
                socket.write_all(wire.as_bytes()).await.unwrap();
            }
            socket.write_all(b"0\r\n\r\n").await.unwrap();
        });
        let out = stream_chat(
            &client().unwrap(),
            &endpoint,
            "gpt-local:latest",
            "synthetic prompt",
        )
        .await
        .unwrap()
        .collect()
        .await;
        server.await.unwrap();
        out
    }

    #[tokio::test]
    async fn fragmented_stream_yields_text_and_final_usage() {
        let events = simulate(&[
            "{\"message\":{\"con",
            "tent\":\"hello \"},\"done\":false}\n",
            "{\"message\":{\"content\":\"world\"},\"done\":true,\"prompt_eval_count\":7,\"eval_count\":2}\n",
        ]).await;
        assert_eq!(
            events,
            [
                Ok(StreamEvent::TextDelta("hello ".into())),
                Ok(StreamEvent::TextDelta("world".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: Some(7),
                    output_tokens: Some(2)
                })),
            ]
        );
    }

    #[tokio::test]
    async fn truncated_or_error_stream_cannot_look_successful() {
        let events = simulate(&["{\"message\":{\"content\":\"partial\"},\"done\":false}\n"]).await;
        assert_eq!(
            events,
            [
                Ok(StreamEvent::TextDelta("partial".into())),
                Err(Error::StreamFailed(PROVIDER))
            ]
        );
        let events = simulate(&["{\"error\":\"should not leak\"}\n"]).await;
        assert_eq!(events, [Err(Error::StreamFailed(PROVIDER))]);
    }

    #[tokio::test]
    async fn missing_counts_are_not_zero() {
        assert_eq!(
            simulate(&["{\"done\":true,\"eval_count\":0}\n"]).await,
            [Ok(StreamEvent::Usage(TokenUsage {
                input_tokens: None,
                output_tokens: Some(0)
            }))]
        );
        assert!(simulate(&["{\"done\":true}\n"]).await.is_empty());
    }
}

#[derive(Deserialize)]
struct Models {
    models: Vec<InstalledModel>,
}

#[derive(Deserialize)]
struct InstalledModel {
    name: String,
}

async fn read_json<T: serde::de::DeserializeOwned>(
    request: reqwest::RequestBuilder,
) -> Result<T, Error> {
    const MAX_BYTES: usize = 8 * 1024 * 1024;
    let response = request
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;
    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    let mut body = Vec::new();
    let mut chunks = response.bytes_stream();
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk.map_err(|_| Error::RequestFailed(PROVIDER))?;
        if chunk.len() > MAX_BYTES - body.len() {
            return Err(Error::RequestFailed(PROVIDER));
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| Error::RequestFailed(PROVIDER))
}

/// Lists the installed models from a native Ollama GET /api/tags endpoint.
pub async fn list_models(
    http: &reqwest::Client,
    endpoint: &str,
) -> Result<Vec<inference_keel_core::ModelInfo>, Error> {
    let wire: Models = read_json(http.get(endpoint)).await?;
    wire.models
        .into_iter()
        .map(|entry| {
            if entry.name.trim().is_empty() {
                return Err(Error::RequestFailed(PROVIDER));
            }
            Ok(inference_keel_core::ModelInfo {
                id: entry.name,
                display_name: None,
                methods: None,
            })
        })
        .collect()
}

use inference_keel_core::{ReasoningEffort, ReasoningEfforts};

#[derive(Deserialize)]
#[serde(untagged)]
enum WireEffort {
    Named(String),
    Toggle(bool),
}

impl From<WireEffort> for ReasoningEffort {
    fn from(raw: WireEffort) -> Self {
        match raw {
            WireEffort::Named(value) => Self::Named(value),
            WireEffort::Toggle(value) => Self::Toggle(value),
        }
    }
}

#[derive(Deserialize)]
struct Details {
    thinking: Option<Thinking>,
}

#[derive(Deserialize)]
struct Thinking {
    values: Vec<WireEffort>,
    default: Option<WireEffort>,
}

fn profile(wire: Details) -> Result<Option<ReasoningEfforts>, Error> {
    wire.thinking
        .map(|thinking| {
            let values: Vec<_> = thinking
                .values
                .into_iter()
                .map(ReasoningEffort::from)
                .collect();
            let default = thinking.default.map(ReasoningEffort::from);
            if default
                .as_ref()
                .is_some_and(|value| !values.contains(value))
            {
                return Err(Error::RequestFailed(PROVIDER));
            }
            Ok(ReasoningEfforts { values, default })
        })
        .transpose()
}

/// Reads effort controls using native Ollama POST /api/show.
pub async fn reasoning_efforts(
    http: &reqwest::Client,
    endpoint: &str,
    model: &str,
) -> Result<Option<ReasoningEfforts>, Error> {
    profile(
        read_json(
            http.post(endpoint)
                .json(&serde_json::json!({ "model": model })),
        )
        .await?,
    )
}

#[cfg(test)]
mod model_tests {
    use super::*;
    #[test]
    fn reasoning_effort_preserves_documented_names_toggles_and_default() {
        let wire =
            serde_json::from_str(r#"{"thinking":{"values":[false,"low","high"],"default":"low"}}"#)
                .unwrap();
        assert_eq!(
            profile(wire).unwrap(),
            Some(ReasoningEfforts {
                values: vec![
                    ReasoningEffort::Toggle(false),
                    ReasoningEffort::Named("low".into()),
                    ReasoningEffort::Named("high".into())
                ],
                default: Some(ReasoningEffort::Named("low".into())),
            })
        );
    }
    #[test]
    fn unavailable_profile_stays_unknown_and_impossible_default_is_rejected() {
        assert_eq!(profile(serde_json::from_str("{}").unwrap()).unwrap(), None);
        let bad =
            serde_json::from_str(r#"{"thinking":{"values":[true],"default":false}}"#).unwrap();
        assert_eq!(profile(bad), Err(Error::RequestFailed(PROVIDER)));
    }
}

#[cfg(test)]
mod effort_wire_tests {
    use super::*;
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        let body =
            serde_json::to_value(request("fixture", "prompt", Some(actual.clone()))).unwrap();
        assert_eq!(body["think"], actual);
        assert!(
            serde_json::to_value(request("fixture", "prompt", None))
                .unwrap()
                .get("think")
                .is_none()
        );

        assert_eq!(actual, serde_json::json!("high"));
        assert_eq!(
            effort_wire(&ReasoningEffort::Toggle(false)).unwrap(),
            serde_json::json!(false)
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
                let (line, _headers, body) = read_request(&mut socket).await;
                assert_eq!(line, "POST /api/show HTTP/1.1");
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&body).unwrap()["model"],
                    "gpt-local:latest"
                );
                respond(
                    &mut socket,
                    "application/json",
                    r#"{"thinking":{"values":[false,"high"],"default":"high"}}"#,
                )
                .await;

                let (mut socket, _) = listener.accept().await.unwrap();
                let (line, headers, body) = read_request(&mut socket).await;
                assert_eq!(line, "POST /api/chat HTTP/1.1");
                let _ = headers;
                let body = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                assert_eq!(body["think"], serde_json::json!(false));
                respond(
                    &mut socket,
                    "application/x-ndjson",
                    r#"{"message":{"content":"fixture"},"done":true}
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
                &format!("{base}/api/chat"),
                "gpt-local:latest",
                "prompt",
                &ReasoningEffort::Toggle(false),
                &format!("{base}/api/show"),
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
                assert_eq!(line, "POST /api/show HTTP/1.1");
                respond(
                    &mut socket,
                    "application/json",
                    r#"{"thinking":{"values":["high"],"default":"high"}}"#,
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
                &format!("{base}/api/chat"),
                "gpt-local:latest",
                "prompt",
                &ReasoningEffort::Toggle(false),
                &format!("{base}/api/show"),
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
