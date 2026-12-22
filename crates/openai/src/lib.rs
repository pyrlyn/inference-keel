#![forbid(unsafe_code)]
use futures_util::{Stream, StreamExt, stream};
use inference_keel_core::{Error, EventStream, Provider, ReasoningEffort, StreamEvent, TokenUsage};
use serde::{Deserialize, Serialize};

const PROVIDER: Provider = Provider::OpenAi;

#[derive(Serialize)]
struct Request<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<serde_json::Value>,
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
}

#[derive(Deserialize)]
struct CompletedResponse {
    status: Option<String>,
    usage: Option<RawUsage>,
}

#[derive(Deserialize)]
struct RawUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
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
        ReasoningEffort::Named(value) => serde_json::json!({"effort": value}),
        _ => return Err(Error::InvalidReasoningEffort(PROVIDER)),
    };
    Ok(wire)
}

fn request<'a>(model: &'a str, prompt: &'a str, wire: Option<serde_json::Value>) -> Request<'a> {
    Request {
        reasoning: wire,
        model,
        input: prompt,
        stream: true,
        store: false,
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
    if api_key.trim().is_empty() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    let response = http
        .post(endpoint)
        .bearer_auth(api_key)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&request(model, prompt, wire))
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;

    if !response.status().is_success() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    Ok(decode(inference_keel_http::events(response, PROVIDER)))
}

fn decode(source: impl Stream<Item = Result<String, Error>> + Send + 'static) -> EventStream {
    Box::pin(stream::try_unfold(
        (Box::pin(source), false),
        |(mut source, terminated)| async move {
            if terminated {
                return Ok(None);
            }
            while let Some(payload) = source.next().await {
                let payload = payload?;
                let event: Envelope<'_> =
                    serde_json::from_str(&payload).map_err(|_| Error::StreamFailed(PROVIDER))?;
                match event.kind {
                    "response.output_text.delta" => {
                        let delta = event.delta.ok_or(Error::StreamFailed(PROVIDER))?;
                        if !delta.is_empty() {
                            return Ok(Some((StreamEvent::TextDelta(delta), (source, false))));
                        }
                    }
                    "response.completed" => {
                        let completed = event.response.ok_or(Error::StreamFailed(PROVIDER))?;
                        if completed
                            .status
                            .as_deref()
                            .is_some_and(|status| status != "completed")
                        {
                            return Err(Error::StreamFailed(PROVIDER));
                        }
                        if let Some(usage) = completed.usage
                            && (usage.input_tokens.is_some() || usage.output_tokens.is_some())
                        {
                            return Ok(Some((
                                StreamEvent::Usage(TokenUsage {
                                    input_tokens: usage.input_tokens,
                                    output_tokens: usage.output_tokens,
                                }),
                                (source, true),
                            )));
                        }
                        return Ok(None);
                    }
                    "response.failed"
                    | "response.incomplete"
                    | "response.refusal.delta"
                    | "response.refusal.done"
                    | "error" => {
                        return Err(Error::StreamFailed(PROVIDER));
                    }
                    _ => {}
                }
            }
            Err(Error::StreamFailed(PROVIDER))
        },
    ))
}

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
            r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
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

    #[test]
    fn native_responses_request_enables_stream_but_not_response_storage() {
        assert_eq!(
            serde_json::to_value(Request {
                reasoning: None,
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
    #[test]
    fn selected_effort_uses_native_wire_shape() {
        let actual = effort_wire(&ReasoningEffort::Named("high".into())).unwrap();
        let body =
            serde_json::to_value(request("fixture", "prompt", Some(actual.clone()))).unwrap();
        assert_eq!(body["reasoning"], actual);
        assert!(
            serde_json::to_value(request("fixture", "prompt", None))
                .unwrap()
                .get("reasoning")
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
                assert_eq!(line, "POST /v1/responses HTTP/1.1");
                assert!(
                    headers
                        .to_ascii_lowercase()
                        .contains("authorization: bearer synthetic-key")
                );
                let body = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                assert_eq!(body["reasoning"], serde_json::json!({"effort":"high"}));
                respond(
                    &mut socket,
                    "text/event-stream",
                    r#"data: {"type":"response.output_text.delta","delta":"fixture"}

data: {"type":"response.completed","response":{"status":"completed"}}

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
                &format!("{base}/v1/responses"),
                "synthetic-key",
                "gpt-6.3-astra",
                "prompt",
                &ReasoningEffort::Named("high".into()),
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
}
