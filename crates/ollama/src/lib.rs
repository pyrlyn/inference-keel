#![forbid(unsafe_code)]
use futures_util::{StreamExt, TryStreamExt, stream};
use inference_keel_core::{Error, EventStream, Provider, StreamEvent, TokenUsage, ToolRequest};
use inference_keel_http::complete_calls::CompleteCalls;
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, io, num::NonZeroU32, time::Duration};
pub mod conversation;
mod tools;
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
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<Options>,
    model: &'a str,
    stream: bool,
    messages: [Message<'a>; 1],
}

/// Runtime options of the request. Without `num_predict` Ollama applies its own limit.
#[derive(Serialize)]
struct Options {
    num_predict: NonZeroU32,
}

impl Options {
    fn new(max_output_tokens: Option<NonZeroU32>) -> Option<Self> {
        max_output_tokens.map(|num_predict| Self { num_predict })
    }
}

/// Ollama names the output limit and a full context window by the same reason.
fn reached_limit(done_reason: Option<&str>) -> bool {
    done_reason == Some("length")
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Deserialize)]
struct Frame {
    done: Option<bool>,
    done_reason: Option<String>,
    message: Option<OutputMessage>,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OutputMessage {
    content: Option<String>,
    role: Option<String>,
    #[serde(default)]
    tool_calls: Vec<tools::WireCall>,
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
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let request = request(model, prompt, None, max_output_tokens);
    send(http, endpoint, request, None).await
}

pub async fn stream_chat_with_effort(
    http: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
    effort: &ReasoningEffort,
    metadata_endpoint: &str,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let profile = reasoning_efforts(http, metadata_endpoint, model).await?;
    inference_keel_core::validate_reasoning_effort(PROVIDER, profile.as_ref(), effort)?;
    let request = request(model, prompt, Some(effort_wire(effort)?), max_output_tokens);
    send(http, endpoint, request, None).await
}

fn effort_wire(effort: &ReasoningEffort) -> Result<serde_json::Value, Error> {
    let wire = match effort {
        ReasoningEffort::Named(value) => serde_json::json!(value),
        ReasoningEffort::Toggle(value) => serde_json::json!(value),
        _ => return Err(Error::InvalidReasoningEffort(PROVIDER)),
    };
    Ok(wire)
}

fn request<'a>(
    model: &'a str,
    prompt: &'a str,
    wire: Option<serde_json::Value>,
    max_output_tokens: Option<NonZeroU32>,
) -> Request<'a> {
    Request {
        think: wire,
        tools: None,
        options: Options::new(max_output_tokens),
        model,
        stream: true,
        messages: [Message {
            role: "user",
            content: prompt,
        }],
    }
}

/// Proposes function calls from a native local, loopback-only Ollama endpoint.
pub async fn stream_with_tools(
    http: &reqwest::Client,
    endpoint: &str,
    input: ToolRequest<'_>,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<EventStream, Error> {
    let mut body = request(input.model, input.prompt, None, max_output_tokens);
    body.tools = Some(tools::definitions(input.tools)?);
    let endpoint = tools::local_endpoint(endpoint)?;
    let calls = CompleteCalls::new(
        input.tools.iter().map(|tool| tool.name.clone()),
        Error::StreamFailed(PROVIDER),
        "ollama-local-",
    );
    send(http, endpoint.as_str(), body, Some(calls)).await
}

async fn send(
    http: &reqwest::Client,
    endpoint: &str,
    body: Request<'_>,
    calls: Option<CompleteCalls>,
) -> Result<EventStream, Error> {
    let response = http
        .post(endpoint)
        .json(&body)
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
        (lines, None::<Result<(), Error>>, VecDeque::new(), calls),
        |(mut lines, mut end, mut pending, mut calls)| async move {
            let failure = Error::StreamFailed(PROVIDER);
            loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some((event, (lines, end, pending, calls))));
                }
                // Text-only API preserves the existing done-frame contract.
                if let Some(end) = end {
                    return end.map(|()| None);
                }
                let line = lines
                    .next()
                    .await
                    .transpose()
                    .map_err(|_| failure)?
                    .ok_or(failure)?;
                if line.is_empty() {
                    continue;
                }
                let frame: Frame = serde_json::from_str(&line).map_err(|_| failure)?;
                if frame.error.is_some() {
                    return Err(failure);
                }
                let done = frame.done.ok_or(failure)?;
                if let Some(message) = frame.message {
                    if !message.tool_calls.is_empty() {
                        let buffer = calls.as_mut().ok_or(failure)?;
                        if message
                            .role
                            .as_deref()
                            .is_some_and(|role| role != "assistant")
                        {
                            return Err(failure);
                        }
                        for call in message.tool_calls {
                            call.push(buffer)?;
                        }
                    }
                    if calls.is_none() && message.content.is_none() {
                        return Err(failure);
                    }
                    if let Some(text) = message.content.filter(|value| !value.is_empty()) {
                        pending.push_back(StreamEvent::TextDelta(text));
                    }
                }
                if done {
                    let cut = reached_limit(frame.done_reason.as_deref());
                    // No tool call of a cut answer is proposed, not even a complete one.
                    if let Some(buffer) = calls.take().filter(|_| !cut) {
                        if frame
                            .done_reason
                            .as_deref()
                            .is_some_and(|reason| reason != "stop")
                        {
                            return Err(failure);
                        }
                        // A completed tool proposal is released only after a clean EOF.
                        while let Some(line) = lines.next().await {
                            if !line.map_err(|_| failure)?.is_empty() {
                                return Err(failure);
                            }
                        }
                        pending.extend(buffer.finish());
                    }
                    if frame.prompt_eval_count.is_some() || frame.eval_count.is_some() {
                        pending.push_back(StreamEvent::Usage(TokenUsage {
                            input_tokens: frame.prompt_eval_count,
                            output_tokens: frame.eval_count,
                        }));
                    }
                    end = Some(if cut {
                        Err(Error::OutputLimitReached(PROVIDER))
                    } else {
                        Ok(())
                    });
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
            None,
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
    async fn answer_that_reaches_the_limit_keeps_its_text_and_usage() {
        assert_eq!(
            simulate(&[
                "{\"message\":{\"content\":\"cut\"},\"done\":true,\"done_reason\":\"length\",\"eval_count\":1}\n",
            ])
            .await,
            [
                Ok(StreamEvent::TextDelta("cut".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: None,
                    output_tokens: Some(1)
                })),
                Err(Error::OutputLimitReached(PROVIDER)),
            ]
        );
    }

    #[test]
    fn output_limit_uses_native_wire_shape() {
        use inference_keel_http::conversation::Protocol;
        for (limit, expected) in [
            (None, None),
            (
                NonZeroU32::new(9000),
                Some(serde_json::json!({"num_predict":9000})),
            ),
        ] {
            let text = serde_json::to_value(request("fixture", "prompt", None, limit)).unwrap();
            assert_eq!(text.get("options"), expected.as_ref());
            let turn = conversation::ChatProtocol::body("fixture", &[], &[], limit).unwrap();
            let turn: serde_json::Value = serde_json::from_slice(&turn).unwrap();
            assert_eq!(turn.get("options"), expected.as_ref());
        }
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
    use inference_keel_test_support::assert_optional_json_field;
    use serde_json::json;
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        assert_eq!(actual, json!("high"));
        assert_optional_json_field("think", actual, |wire| {
            request("fixture", "prompt", wire, None)
        });
        assert_eq!(
            effort_wire(&ReasoningEffort::Toggle(false)).unwrap(),
            json!(false)
        );
    }
}

#[cfg(test)]
mod effort_http_tests {
    use super::*;
    use inference_keel_test_support::{Exchange, run};
    use serde_json::json;
    fn model_metadata(body: &'static str) -> Exchange<'static> {
        Exchange::new("POST /api/show HTTP/1.1", "application/json", body)
            .json_fields(json!({"model":"gpt-local:latest"}))
    }
    async fn selected(client: &reqwest::Client, base: &str) -> Result<EventStream, Error> {
        stream_chat_with_effort(
            client,
            &format!("{base}/api/chat"),
            "gpt-local:latest",
            "prompt",
            &ReasoningEffort::Toggle(false),
            &format!("{base}/api/show"),
            None,
        )
        .await
    }
    #[tokio::test]
    async fn explicit_effort_reaches_native_http_request_and_streams() {
        let metadata = model_metadata(r#"{"thinking":{"values":[false,"high"],"default":"high"}}"#);
        let exchange = Exchange::new(
            "POST /api/chat HTTP/1.1",
            "application/x-ndjson",
            r#"{"message":{"content":"fixture"},"done":true}
"#,
        )
        .json_fields(json!({"think":false}));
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
        let metadata = model_metadata(r#"{"thinking":{"values":["high"],"default":"high"}}"#);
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
