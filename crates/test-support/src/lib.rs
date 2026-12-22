#![forbid(unsafe_code)]
//! Shared bounded, synthetic loopback HTTP fixtures for adapter tests.
//! Only a dev-dependency of the adapters; no production client uses this.
use serde_json::Value;
use std::{borrow::Cow, future::Future, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::timeout,
};

pub struct Exchange<'a> {
    request_line: &'a str,
    headers: Vec<(&'a str, &'a str)>,
    absent_headers: Vec<&'a str>,
    body_fields: Option<Value>,
    response_type: &'a str,
    response_body: Cow<'a, str>,
}
impl<'a> Exchange<'a> {
    pub fn new(
        request_line: &'a str,
        response_type: &'a str,
        response_body: impl Into<Cow<'a, str>>,
    ) -> Self {
        Self {
            request_line,
            headers: Vec::new(),
            absent_headers: Vec::new(),
            body_fields: None,
            response_type,
            response_body: response_body.into(),
        }
    }
    pub fn header(mut self, name: &'a str, value: &'a str) -> Self {
        self.headers.push((name, value));
        self
    }
    pub fn absent_header(mut self, name: &'a str) -> Self {
        self.absent_headers.push(name);
        self
    }
    /// Match each listed top-level JSON field against the actual body.
    /// An absent expectation requires an empty request body.
    pub fn json_fields(mut self, fields: Value) -> Self {
        assert!(fields.is_object());
        self.body_fields = Some(fields);
        self
    }
    async fn verify_and_respond(self, socket: &mut TcpStream) {
        let (headers, body) = read_request(socket).await;
        assert_eq!(headers.lines().next().unwrap(), self.request_line);
        for (name, value) in self.headers {
            assert!(
                headers.lines().skip(1).any(|line| line
                    .split_once(':')
                    .is_some_and(|(k, v)| k.eq_ignore_ascii_case(name) && v.trim() == value)),
                "missing expected fixture header {name}"
            );
        }
        for name in self.absent_headers {
            assert!(
                !headers.lines().skip(1).any(|line| line
                    .split_once(':')
                    .is_some_and(|(key, _)| key.eq_ignore_ascii_case(name))),
                "unexpected fixture header {name}"
            );
        }
        if let Some(fields) = self.body_fields {
            let actual: Value = serde_json::from_slice(&body).unwrap();
            for (name, value) in fields.as_object().unwrap() {
                assert_eq!(
                    actual.get(name),
                    Some(value),
                    "unexpected wire field {name}"
                );
            }
        } else {
            assert!(body.is_empty());
        }
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.response_type,
            self.response_body.len()
        );
        socket.write_all(header.as_bytes()).await.unwrap();
        socket
            .write_all(self.response_body.as_bytes())
            .await
            .unwrap();
        socket.shutdown().await.unwrap();
    }
}

async fn read_request(socket: &mut TcpStream) -> (String, Vec<u8>) {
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
            assert!(len < 16_384);
            if bytes.len() >= end + 4 + len {
                return (headers, bytes[end + 4..end + 4 + len].to_vec());
            }
        }
        let mut buf = [0; 1024];
        let n = socket.read(&mut buf).await.unwrap();
        assert!(n > 0);
        bytes.extend_from_slice(&buf[..n]);
        assert!(bytes.len() < 16_384);
    }
}

/// Runs the caller's complete interaction with exactly the expected exchanges.
/// The listener is dropped when all exchanges finish; no unexpected requests
/// can succeed. A five-second timeout also catches missing exchanges.
pub async fn run<T, F, Fut>(exchanges: Vec<Exchange<'static>>, client_test: F) -> T
where
    F: FnOnce(reqwest::Client, String) -> Fut,
    Fut: Future<Output = T>,
{
    timeout(Duration::from_secs(5), async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for exchange in exchanges {
                let (mut socket, _) = listener.accept().await.unwrap();
                exchange.verify_and_respond(&mut socket).await;
            }
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let output = client_test(client, base).await;
        server.await.unwrap();
        output
    })
    .await
    .expect("loopback fixture timed out")
}

/// Assert both explicit selection and omitted/default request serialization.
pub fn assert_optional_json_field<T: serde::Serialize>(
    field: &str,
    expected: Value,
    build: impl Fn(Option<Value>) -> T,
) {
    let selected = serde_json::to_value(build(Some(expected.clone()))).unwrap();
    assert_eq!(selected.get(field), Some(&expected));
    let default = serde_json::to_value(build(None)).unwrap();
    assert!(default.get(field).is_none());
}

/// Exercise the same transaction contract on every native conversation:
/// invalid results are rejected before the next HTTP exchange; an explicit
/// failed response preserves state; a retry commits; stale results fail.
pub async fn assert_two_call_retry<P: inference_keel_http::conversation::Protocol>(
    conversation: &mut inference_keel_http::conversation::Conversation<P>,
    client: &reqwest::Client,
    endpoint: &str,
    failure: inference_keel_core::Error,
    expected_final: inference_keel_core::ToolTurn,
) {
    use inference_keel_core::{Error, FunctionResult};
    let original = conversation.turn().clone();
    assert_eq!(original.calls.len(), 2);
    let result = |id: &str, output: &str| FunctionResult {
        call_id: id.into(),
        output: output.into(),
    };
    let a = result(&original.calls[0].call_id, "A");
    let b = result(&original.calls[1].call_id, "B");
    for invalid in [
        vec![],
        vec![a.clone()],
        vec![a.clone(), a.clone()],
        vec![a.clone(), result("unknown", "B")],
    ] {
        assert_eq!(
            conversation
                .submit(client, endpoint, "synthetic-key", &invalid)
                .await,
            Err(Error::InvalidToolResults)
        );
    }
    let results = [b, a];
    assert_eq!(
        conversation
            .submit(client, endpoint, "synthetic-key", &results)
            .await,
        Err(failure)
    );
    assert_eq!(conversation.turn(), &original);
    assert_eq!(
        conversation
            .submit(client, endpoint, "synthetic-key", &results)
            .await
            .unwrap(),
        &expected_final
    );
    assert_eq!(
        conversation
            .submit(client, endpoint, "synthetic-key", &results)
            .await,
        Err(Error::InvalidToolResults)
    );
}
