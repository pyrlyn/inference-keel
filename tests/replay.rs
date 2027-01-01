//! Provider streams from files, replayed on loopback through the public API.
//! `docs/testing.md` says where each file comes from and how to add one.
#![cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama"
))]

use futures_util::StreamExt;
use inference_keel::{
    Capability, Client, Error, FunctionTool, Provider, ProviderConfig, StreamEvent, TokenUsage,
    ToolRequest,
};
use inference_keel_test_support::{Exchange, run};
use serde_json::{Value, json};

const KEY: &str = "synthetic-secret-key";
const SSE: &str = "text/event-stream";
const NDJSON: &str = "application/x-ndjson";

struct Replay {
    file: &'static str,
    stream: &'static str,
    provider: Provider,
    /// Appended to the loopback origin to form the configured endpoint.
    base_path: &'static str,
    request_line: &'static str,
    /// The declared function; a stream without one is replayed as a text request too.
    tool: Option<&'static str>,
    text: &'static str,
    arguments: Option<&'static str>,
    usage: Option<(u64, u64)>,
}

macro_rules! replay {
    ($provider:ident, $file:literal, $tool:expr, $text:literal, $arguments:expr, $usage:expr) => {
        Replay {
            file: $file,
            stream: include_str!(concat!("streams/", $file)),
            provider: Provider::$provider,
            base_path: base_path(Provider::$provider),
            request_line: request_line(Provider::$provider),
            tool: $tool,
            text: $text,
            arguments: $arguments,
            usage: $usage,
        }
    };
}

const fn base_path(provider: Provider) -> &'static str {
    match provider {
        Provider::OpenAi | Provider::Anthropic => "/v1",
        Provider::Gemini => "/v1beta",
        _ => "",
    }
}

const fn request_line(provider: Provider) -> &'static str {
    match provider {
        Provider::OpenAi => "POST /v1/responses HTTP/1.1",
        Provider::Anthropic => "POST /v1/messages HTTP/1.1",
        Provider::Gemini => "POST /v1beta/models/fixture:streamGenerateContent?alt=sse HTTP/1.1",
        _ => "POST /api/chat HTTP/1.1",
    }
}

const REPLAYS: [Replay; 9] = [
    replay!(
        OpenAi,
        "openai-text.sse",
        None,
        "Hi there! How can I assist you today?",
        None,
        Some((37, 11))
    ),
    replay!(
        OpenAi,
        "openai-tool-call.sse",
        Some("get_current_weather"),
        "",
        Some(r#"{"location":"Boston, MA","unit":"celsius"}"#),
        Some((291, 23))
    ),
    replay!(
        Anthropic,
        "anthropic-text.sse",
        None,
        "Hello!",
        None,
        Some((25, 15))
    ),
    replay!(
        Anthropic,
        "anthropic-thinking-text.sse",
        None,
        "Synthetic answer.",
        None,
        None
    ),
    replay!(
        Anthropic,
        "anthropic-tool-call.sse",
        Some("get_weather"),
        "Okay, let's check the weather for San Francisco, CA:",
        Some(r#"{"location": "San Francisco, CA"}"#),
        Some((472, 89))
    ),
    replay!(
        Gemini,
        "gemini-text.sse",
        None,
        "The capital of Wyoming is **Cheyenne**.\n",
        None,
        Some((7, 10))
    ),
    replay!(
        Gemini,
        "gemini-tool-call.sse",
        Some("now"),
        "",
        Some("{}"),
        Some((38, 6))
    ),
    replay!(
        Ollama,
        "ollama-text.ndjson",
        None,
        "The sky is blue.",
        None,
        Some((26, 282))
    ),
    replay!(
        Ollama,
        "ollama-tool-call.ndjson",
        Some("get_weather"),
        "",
        Some(r#"{"city":"Tokyo"}"#),
        Some((169, 15))
    ),
];

/// The replays whose adapter is part of this build.
fn enabled() -> impl Iterator<Item = &'static Replay> {
    let client = Client::new().unwrap();
    REPLAYS
        .iter()
        .filter(move |replay| client.supports(replay.provider, Capability::TextStreaming))
}

impl Replay {
    fn client(&self, origin: &str) -> Client {
        let config = ProviderConfig::new().endpoint(format!("{origin}{}", self.base_path));
        let config = match self.provider {
            Provider::Ollama => config,
            _ => config.api_key(KEY),
        };
        Client::new()
            .unwrap()
            .with_provider(self.provider, config)
            .unwrap()
    }

    fn exchange(&self) -> Exchange<'static> {
        let content_type = if self.file.ends_with(".ndjson") {
            NDJSON
        } else {
            SSE
        };
        Exchange::new(self.request_line, content_type, self.stream).json_fields(json!({}))
    }

    fn usage(&self) -> Option<TokenUsage> {
        self.usage.map(|(input, output)| TokenUsage {
            input_tokens: Some(input),
            output_tokens: Some(output),
        })
    }

    async fn text_request(&'static self) -> Vec<Result<StreamEvent, Error>> {
        run(vec![self.exchange()], |_, origin| async move {
            let client = self.client(&origin);
            let stream = client.stream(self.provider, "fixture", "prompt").await;
            stream.unwrap().collect().await
        })
        .await
    }

    async fn tool_request(&'static self) -> Vec<Result<StreamEvent, Error>> {
        let tools = [FunctionTool {
            name: self.tool.unwrap_or("unused").into(),
            description: "Synthetic tool".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
            strict: false,
        }];
        run(vec![self.exchange()], |_, origin| async move {
            let client = self.client(&origin);
            let request = ToolRequest {
                model: "fixture",
                prompt: "prompt",
                tools: &tools,
            };
            let stream = client.stream_with_tools(self.provider, KEY, request).await;
            stream.unwrap().collect().await
        })
        .await
    }

    /// Joined text, then the calls, then the usage: the order every adapter promises.
    fn assert_events(&self, events: Vec<Result<StreamEvent, Error>>) {
        let mut text = String::new();
        let mut calls = Vec::new();
        let mut usage = None;
        for event in events {
            match event.unwrap_or_else(|error| panic!("{}: {error}", self.file)) {
                StreamEvent::TextDelta(delta) => {
                    assert!(calls.is_empty() && usage.is_none(), "{}", self.file);
                    text.push_str(&delta);
                }
                StreamEvent::ToolCall(call) => {
                    assert_eq!(usage, None, "{}", self.file);
                    calls.push(call);
                }
                StreamEvent::Usage(reported) => assert_eq!(
                    usage.replace(reported),
                    None,
                    "{}: usage is reported once",
                    self.file
                ),
                other => panic!("{}: unexpected {other:?}", self.file),
            }
        }
        assert_eq!(text, self.text, "{}", self.file);
        assert_eq!(usage, self.usage(), "{}", self.file);
        let called: Vec<_> = calls
            .iter()
            .map(|call| (call.name.as_str(), json_value(&call.arguments_json)))
            .collect();
        let expected: Vec<_> = self
            .arguments
            .map(|arguments| (self.tool.unwrap(), json_value(arguments)))
            .into_iter()
            .collect();
        assert_eq!(called, expected, "{}", self.file);
        assert!(
            calls
                .iter()
                .all(|call| !call.call_id.is_empty() && !call.item_id.is_empty()),
            "{}",
            self.file
        );
    }

    /// The JSON payloads of the file, without the SSE framing.
    fn payloads(&self) -> Vec<Value> {
        self.stream
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("event: "))
            .map(|line| json_value(line.strip_prefix("data: ").unwrap_or(line)))
            .collect()
    }
}

fn json_value(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[tokio::test]
async fn text_streams_decode_through_a_text_request() {
    for replay in enabled().filter(|replay| replay.tool.is_none()) {
        replay.assert_events(replay.text_request().await);
    }
}

#[tokio::test]
async fn every_stream_decodes_through_a_tool_request() {
    for replay in enabled() {
        replay.assert_events(replay.tool_request().await);
    }
}

/// Keys whose value names an account, a request or an opaque provider state.
const IDENTIFYING_KEYS: [&str; 14] = [
    "id",
    "item_id",
    "call_id",
    "responseId",
    "previous_response_id",
    "prompt_cache_key",
    "safety_identifier",
    "user",
    "organization",
    "project",
    "signature",
    "thoughtSignature",
    "encrypted_content",
    "container",
];

fn assert_redacted(file: &str, value: &Value) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                if IDENTIFYING_KEYS.contains(&key.as_str()) {
                    let redacted = match value {
                        Value::Null => true,
                        Value::String(text) => text.is_empty() || text.contains("fixture"),
                        _ => false,
                    };
                    assert!(redacted, "{file}: `{key}` is not redacted");
                }
                assert_redacted(file, value);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| assert_redacted(file, item)),
        Value::String(text) => {
            for secret in ["sk-", "AIza", "Bearer ", "org-", "proj_", "@"] {
                assert!(!text.contains(secret), "{file}: contains `{secret}`");
            }
        }
        _ => {}
    }
}

#[test]
fn stream_files_hold_no_credentials_or_account_data() {
    for replay in &REPLAYS {
        let payloads = replay.payloads();
        assert!(!payloads.is_empty(), "{}", replay.file);
        for payload in &payloads {
            assert_redacted(replay.file, payload);
        }
    }
}

#[test]
fn every_stream_file_is_replayed() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams");
    let mut files: Vec<_> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    let mut replayed: Vec<_> = REPLAYS.iter().map(|replay| replay.file).collect();
    replayed.sort_unstable();
    assert_eq!(files, replayed);
}
