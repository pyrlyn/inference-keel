//! Keys and endpoints supplied in code, exercised through the facade on loopback.
#![cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama"
))]

use futures_util::StreamExt;
use inference_keel::{
    Capability, Client, Error, FunctionTool, Provider, ProviderConfig, StreamEvent, ToolRequest,
};
use inference_keel_test_support::{Exchange, run};
use serde_json::json;

const KEY: &str = "synthetic-secret-key";

struct Fixture {
    provider: Provider,
    /// Appended to the loopback origin to form the configured endpoint.
    base_path: &'static str,
    key_header: Option<(&'static str, &'static str)>,
    list: &'static str,
    chat: &'static str,
    stream_type: &'static str,
    stream: &'static str,
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        provider: Provider::OpenAi,
        base_path: "/gateway/v1",
        key_header: Some(("authorization", "Bearer synthetic-secret-key")),
        list: "GET /gateway/v1/models HTTP/1.1",
        chat: "POST /gateway/v1/responses HTTP/1.1",
        stream_type: "text/event-stream",
        stream: "data: {\"type\":\"response.output_text.delta\",\"delta\":\"fixture\"}\n\n\
                 data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    },
    Fixture {
        provider: Provider::Anthropic,
        base_path: "/gateway/v1",
        key_header: Some(("x-api-key", KEY)),
        list: "GET /gateway/v1/models?limit=100 HTTP/1.1",
        chat: "POST /gateway/v1/messages HTTP/1.1",
        stream_type: "text/event-stream",
        stream: "data: {\"type\":\"message_start\",\"message\":{}}\n\n\
                 data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
                 data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"fixture\"}}\n\n\
                 data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
                 data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n\
                 data: {\"type\":\"message_stop\"}\n\n",
    },
    Fixture {
        provider: Provider::Gemini,
        base_path: "/gateway/v1beta",
        key_header: Some(("x-goog-api-key", KEY)),
        list: "GET /gateway/v1beta/models HTTP/1.1",
        chat: "POST /gateway/v1beta/models/fixture:streamGenerateContent?alt=sse HTTP/1.1",
        stream_type: "text/event-stream",
        stream: "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"fixture\"}]},\"finishReason\":\"STOP\"}]}\n\n",
    },
    Fixture {
        provider: Provider::Ollama,
        base_path: "",
        key_header: None,
        list: "GET /api/tags HTTP/1.1",
        chat: "POST /api/chat HTTP/1.1",
        stream_type: "application/x-ndjson",
        stream: "{\"message\":{\"content\":\"fixture\"},\"done\":true}\n",
    },
];

/// The fixtures whose adapter is part of this build.
fn enabled() -> impl Iterator<Item = &'static Fixture> {
    let client = Client::new().unwrap();
    FIXTURES
        .iter()
        .filter(move |f| client.supports(f.provider, Capability::TextStreaming))
}

impl Fixture {
    fn config(&self, origin: &str) -> ProviderConfig {
        let config = ProviderConfig::new().endpoint(format!("{origin}{}", self.base_path));
        match self.key_header {
            Some(_) => config.api_key(KEY),
            None => config,
        }
    }

    fn client(&self, origin: &str) -> Client {
        Client::new()
            .unwrap()
            .with_provider(self.provider, self.config(origin))
            .unwrap()
    }

    fn authenticated(&self, exchange: Exchange<'static>) -> Exchange<'static> {
        match self.key_header {
            Some((name, value)) => exchange.header(name, value),
            None => exchange
                .absent_header("authorization")
                .absent_header("x-api-key"),
        }
    }
}

#[tokio::test]
async fn text_stream_uses_the_key_and_endpoint_supplied_in_code() {
    for fixture in enabled() {
        let exchange = Exchange::new(fixture.chat, fixture.stream_type, fixture.stream);
        let exchange = fixture.authenticated(exchange).json_fields(json!({}));
        let events = run(vec![exchange], |_, origin| async move {
            let client = fixture.client(&origin);
            let stream = client.stream(fixture.provider, "fixture", "prompt").await;
            stream.unwrap().collect::<Vec<_>>().await
        })
        .await;
        assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
    }
}

#[tokio::test]
async fn tool_requests_use_the_endpoint_but_keep_their_explicit_key() {
    let tools = [FunctionTool {
        name: "find".into(),
        description: "Find value".into(),
        parameters_json: r#"{"type":"object"}"#.into(),
        strict: false,
    }];
    let request = ToolRequest {
        model: "fixture",
        prompt: "prompt",
        tools: &tools,
    };
    for fixture in enabled() {
        let exchange = Exchange::new(fixture.chat, fixture.stream_type, fixture.stream);
        let exchange = fixture.authenticated(exchange).json_fields(json!({}));
        let events = run(vec![exchange], |_, origin| async move {
            let endpoint = format!("{origin}{}", fixture.base_path);
            let client = Client::new()
                .unwrap()
                .with_provider(fixture.provider, ProviderConfig::new().endpoint(endpoint))
                .unwrap();
            let stream = client.stream_with_tools(fixture.provider, KEY, request);
            stream.await.unwrap().collect::<Vec<_>>().await
        })
        .await;
        assert_eq!(events, [Ok(StreamEvent::TextDelta("fixture".into()))]);
    }
}

#[tokio::test]
async fn neither_errors_nor_debug_output_reveal_the_key() {
    for fixture in enabled() {
        // A hostile or careless server repeats the key in a body that fails to decode.
        let exchange = Exchange::new(fixture.list, "application/json", format!("\"{KEY}\""));
        let exchange = fixture.authenticated(exchange);
        let (config, client, error) = run(vec![exchange], |_, origin| async move {
            let client = fixture.client(&origin);
            let error = client.list_models(fixture.provider).await.unwrap_err();
            (fixture.config(&origin), client, error)
        })
        .await;
        assert_eq!(error, Error::RequestFailed(fixture.provider));
        for text in [
            format!("{config:?} {config:#?}"),
            format!("{client:?} {client:#?}"),
            format!("{error:?} {error}"),
        ] {
            assert!(!text.contains(KEY), "{text}");
        }
    }
}

#[test]
fn rejected_configuration_names_the_provider_but_no_secret() {
    for fixture in enabled() {
        let provider = fixture.provider;
        let mut configs: Vec<_> = [
            "",
            "gateway.example/v1",
            "ftp://gateway.example/v1",
            "http://gateway.example/v1",
            "http://localhost.example/v1",
            "https://user:synthetic-secret-key@gateway.example/v1",
            "https://synthetic-secret-key@gateway.example/v1",
            "https://gateway.example/v1?key=synthetic-secret-key",
            "https://gateway.example/v1#synthetic-secret-key",
        ]
        .map(|endpoint| ProviderConfig::new().endpoint(endpoint))
        .into();
        if provider == Provider::Ollama {
            configs.push(ProviderConfig::new().api_key(KEY));
            configs.push(ProviderConfig::new().api_key_from_environment());
            configs.push(ProviderConfig::new().endpoint("https://127.0.0.1:11434"));
            configs.push(ProviderConfig::new().endpoint("http://127.0.0.1:11434/proxy"));
        } else {
            for key in ["", "  ", "synthetic-secret-key\n", "synthetic-secret-key é"] {
                configs.push(ProviderConfig::new().api_key(key));
            }
        }
        for config in configs {
            let shown = format!("{config:?}");
            let error = Client::new()
                .unwrap()
                .with_provider(provider, config)
                .unwrap_err();
            assert_eq!(error, Error::InvalidConfiguration(provider));
            for text in [shown, format!("{error:?} {error}")] {
                assert!(!text.contains(KEY), "{text}");
            }
        }
    }
}

#[test]
fn a_provider_without_text_streaming_has_nothing_to_configure() {
    let error = Client::new()
        .unwrap()
        .with_provider(Provider::OllamaCloud, ProviderConfig::new().api_key(KEY))
        .unwrap_err();
    assert_eq!(
        error,
        Error::Unsupported {
            provider: Provider::OllamaCloud,
            capability: Capability::TextStreaming,
        }
    );
}
