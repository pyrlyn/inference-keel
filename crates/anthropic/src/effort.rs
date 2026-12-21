use inference_keel_core::{Error, Provider, ReasoningEffort, ReasoningEfforts};
use reqwest::{Url, header::HeaderValue};
use serde::Deserialize;

const FAILURE: Error = Error::RequestFailed(Provider::Anthropic);
const MAX_MODEL_BYTES: usize = 1_048_576;
// Version explicitly documented for the capability-rich Models response.
// This is independent from whichever version the Messages adapter pins.
const MODELS_VERSION: &str = "2026-10-21";

#[derive(Deserialize)]
struct Model {
    capabilities: Option<Capabilities>,
}

#[derive(Deserialize)]
struct Capabilities {
    effort: Option<Effort>,
}

#[derive(Deserialize)]
struct Effort {
    supported: bool,
    low: Option<Support>,
    medium: Option<Support>,
    high: Option<Support>,
    xhigh: Option<Support>,
    max: Option<Support>,
}

#[derive(Deserialize)]
struct Support {
    supported: bool,
}

fn parse_efforts(bytes: &[u8]) -> Result<Option<ReasoningEfforts>, Error> {
    let model: Model = serde_json::from_slice(bytes).map_err(|_| FAILURE)?;
    let Some(effort) = model.capabilities.and_then(|caps| caps.effort) else {
        return Ok(None);
    };
    if !effort.supported {
        return Ok(Some(ReasoningEfforts {
            values: vec![],
            default: None,
        }));
    }
    let values: Vec<_> = [
        ("low", effort.low),
        ("medium", effort.medium),
        ("high", effort.high),
        ("xhigh", effort.xhigh),
        ("max", effort.max),
    ]
    .into_iter()
    .filter(|(_, support)| support.as_ref().is_some_and(|value| value.supported))
    .map(|(label, _)| ReasoningEffort::Named(label.to_owned()))
    .collect();
    // A true capability without known tier flags does not tell callers
    // the allowed values. The Models endpoint does not expose a default.
    Ok((!values.is_empty()).then_some(ReasoningEfforts {
        values,
        default: None,
    }))
}

fn model_url(models_endpoint: &str, model: &str) -> Result<Url, Error> {
    if model.is_empty()
        || model.len() > 512
        || matches!(model, "." | "..")
        || model
            .bytes()
            .any(|c| !c.is_ascii_alphanumeric() && !matches!(c, b'-' | b'_' | b'.'))
    {
        return Err(Error::InvalidModel);
    }
    let mut url = Url::parse(models_endpoint).map_err(|_| FAILURE)?;
    if !matches!(url.scheme(), "https" | "http")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || url.query_pairs().any(|(name, _)| name == "model_id")
    {
        return Err(FAILURE);
    }
    url.path_segments_mut()
        .map_err(|_| FAILURE)?
        .pop_if_empty()
        .push(model);
    Ok(url)
}

/// Query Claude's documented model metadata rather than inferring tiers from
/// an alias. An explicitly unsupported capability has an empty values list;
/// missing tier metadata or an unavailable default remains unknown.
///
/// <https://platform.claude.com/docs/en/api/models/retrieve>
pub async fn model_efforts(
    http: &reqwest::Client,
    models_endpoint: &str,
    api_key: &str,
    model: &str,
) -> Result<Option<ReasoningEfforts>, Error> {
    let endpoint = model_url(models_endpoint, model)?;
    let mut key = HeaderValue::from_str(api_key)
        .ok()
        .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(FAILURE)?;
    key.set_sensitive(true);
    let mut response = http
        .get(endpoint)
        .header("x-api-key", key)
        .header("anthropic-version", MODELS_VERSION)
        .header("accept", "application/json")
        .send()
        .await
        .map_err(|_| FAILURE)?;
    if !response.status().is_success()
        || response
            .content_length()
            .is_some_and(|n| n > MAX_MODEL_BYTES as u64)
    {
        return Err(FAILURE);
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| FAILURE)? {
        if chunk.len() > MAX_MODEL_BYTES - body.len() {
            return Err(FAILURE);
        }
        body.extend_from_slice(&chunk);
    }
    parse_efforts(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAYLOAD: &[u8] = br#"{"id":"fixture-v1","capabilities":{"effort":{"supported":true,"low":{"supported":true},"medium":null,"high":{"supported":true},"max":{"supported":false},"xhigh":{"supported":true},"some_future_field":{"supported":true}}}}"#;

    #[test]
    fn maps_only_supported_levels_and_never_invents_default() {
        let parsed = parse_efforts(PAYLOAD).unwrap().unwrap();
        assert_eq!(
            parsed.values,
            [
                ReasoningEffort::Named("low".into()),
                ReasoningEffort::Named("high".into()),
                ReasoningEffort::Named("xhigh".into()),
            ]
        );
        assert!(parsed.default.is_none());
    }

    #[test]
    fn missing_capability_is_distinct_from_explicitly_unsupported() {
        for missing in [
            br#"{"capabilities":null}"#.as_slice(),
            br#"{"capabilities":{"effort":null}}"#.as_slice(),
            br#"{"capabilities":{"effort":{"supported":true}}}"#.as_slice(),
        ] {
            assert_eq!(parse_efforts(missing), Ok(None));
        }
        assert_eq!(
            parse_efforts(br#"{"capabilities":{"effort":{"supported":false}}}"#),
            Ok(Some(ReasoningEfforts {
                values: vec![],
                default: None
            })),
        );
        assert!(parse_efforts(br#"{"capabilities":{"effort":{"supported":"yes"}}}"#).is_err());
    }

    #[test]
    fn route_stays_under_models_and_rejects_path_syntax() {
        let base = "https://api.anthropic.com/v1/models/";
        assert_eq!(
            model_url(base, "claude-example-5.5").unwrap().path(),
            "/v1/models/claude-example-5.5"
        );
        for invalid in [
            "",
            ".",
            "..",
            "../messages",
            "a/b",
            "a\\b",
            "%2e%2e",
            "m?q",
            "m#f",
        ] {
            assert_eq!(model_url(base, invalid), Err(Error::InvalidModel));
        }
    }

    #[tokio::test]
    async fn loopback_reads_official_model_route_with_scoped_headers() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
            time::{Duration, timeout},
        };
        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}/v1/models", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut bytes = Vec::new();
                while !bytes.ends_with(b"\r\n\r\n") {
                    let mut buffer = [0; 1024];
                    let n = socket.read(&mut buffer).await.unwrap();
                    assert!(n > 0);
                    bytes.extend_from_slice(&buffer[..n]);
                    assert!(bytes.len() < 8192);
                }
                let request = std::str::from_utf8(&bytes).unwrap();
                assert!(request.starts_with("GET /v1/models/fixture-v1 HTTP/1.1\r\n"));
                for expected in ["x-api-key: synthetic-key", "anthropic-version: 2026-10-21"] {
                    assert!(request.lines().any(|line| line.eq_ignore_ascii_case(expected)));
                }
                let header = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", PAYLOAD.len());
                socket.write_all(header.as_bytes()).await.unwrap();
                socket.write_all(PAYLOAD).await.unwrap();
            });
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let parsed = model_efforts(&http, &endpoint, "synthetic-key", "fixture-v1").await.unwrap();
            assert_eq!(parsed, parse_efforts(PAYLOAD).unwrap());
            server.await.unwrap();
        }).await.unwrap();
    }
}
