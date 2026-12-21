use std::collections::HashSet;

use inference_keel_core::{Error, ModelInfo, Provider};
use reqwest::{Url, header::HeaderValue};
use serde::Deserialize;

const FAILURE: Error = Error::RequestFailed(Provider::Anthropic);
// Match the pinned version of the Claude Messages adapter.
const VERSION: &str = "2023-06-01";
const PAGE_SIZE: usize = 100;
const MAX_PAGES: usize = 64;
const MAX_PAGE_BYTES: usize = 1_048_576;

#[derive(Deserialize)]
struct Page {
    data: Vec<Model>,
    has_more: bool,
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
    display_name: Option<String>,
}

#[derive(Default)]
struct Catalog {
    items: Vec<ModelInfo>,
    ids: HashSet<String>,
    after: Option<String>,
}

impl Catalog {
    fn add_page(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        let page: Page = serde_json::from_slice(bytes).map_err(|_| FAILURE)?;
        if page.data.len() > PAGE_SIZE {
            return Err(FAILURE);
        }
        if page.has_more
            && page.data.last().is_none_or(|last| {
                page.last_id.as_deref() != Some(last.id.as_str())
                    || self.ids.contains(last.id.as_str())
            })
        {
            return Err(FAILURE);
        }
        for model in page.data {
            if model.id.trim().is_empty() || !self.ids.insert(model.id.clone()) {
                return Err(FAILURE);
            }
            self.items.push(ModelInfo {
                id: model.id,
                display_name: model.display_name,
                methods: None,
            });
        }
        self.after = page.last_id;
        Ok(page.has_more)
    }

    fn url(&self, endpoint: &Url) -> Url {
        let mut url = endpoint.clone();
        let mut query = url.query_pairs_mut();
        query.append_pair("limit", &PAGE_SIZE.to_string());
        if let Some(after) = &self.after {
            query.append_pair("after_id", after);
        }
        drop(query);
        url
    }
}

/// List the models visible to the supplied inference key, following every page.
/// `endpoint` is the complete /v1/models URL; production uses api.anthropic.com.
pub async fn list_models(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<ModelInfo>, Error> {
    let endpoint = Url::parse(endpoint).map_err(|_| FAILURE)?;
    let mut key = HeaderValue::from_str(api_key)
        .ok()
        .filter(|key| !key.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(FAILURE)?;
    key.set_sensitive(true);
    let mut catalog = Catalog::default();
    for _ in 0..MAX_PAGES {
        let mut response = http
            .get(catalog.url(&endpoint))
            .header("x-api-key", key.clone())
            .header("anthropic-version", VERSION)
            .header("accept", "application/json")
            .send()
            .await
            .map_err(|_| FAILURE)?;
        if !response.status().is_success()
            || response
                .content_length()
                .is_some_and(|n| n > MAX_PAGE_BYTES as u64)
        {
            return Err(FAILURE);
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|_| FAILURE)? {
            if chunk.len() > MAX_PAGE_BYTES - body.len() {
                return Err(FAILURE);
            }
            body.extend_from_slice(&chunk);
        }
        if !catalog.add_page(&body)? {
            return Ok(catalog.items);
        }
    }
    Err(FAILURE)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: &[u8] = br#"{"data":[{"id":"fixture+one &/","display_name":"First"}],"has_more":true,"last_id":"fixture+one &/"}"#;
    const LAST: &[u8] =
        br#"{"data":[{"id":"fixture-two"}],"has_more":false,"last_id":"fixture-two"}"#;

    #[test]
    fn pagination_encodes_opaque_cursor_and_preserves_unknown_metadata() {
        let mut catalog = Catalog::default();
        assert!(catalog.add_page(FIRST).unwrap());
        let base = Url::parse("http://localhost/v1/models").unwrap();
        let next = catalog.url(&base);
        assert_eq!(
            next.query_pairs()
                .map(|(k, v)| (k.into_owned(), v.into_owned()))
                .collect::<Vec<_>>(),
            [
                ("limit".to_owned(), "100".to_owned()),
                ("after_id".to_owned(), "fixture+one &/".to_owned())
            ]
        );
        assert!(!catalog.add_page(LAST).unwrap());
        assert_eq!(catalog.items.len(), 2);
        assert_eq!(catalog.items[0].display_name.as_deref(), Some("First"));
        assert!(catalog.items[0].methods.is_none());
        assert_eq!(catalog.items[1].id, "fixture-two");
        assert!(catalog.items[1].display_name.is_none());
    }

    #[test]
    fn broken_pagination_never_returns_partial_success() {
        for malformed in [
            br#"{"data":[],"has_more":true,"last_id":"x"}"#.as_slice(),
            br#"{"data":[{"id":"x"}],"has_more":true,"last_id":null}"#.as_slice(),
            br#"{"data":[{"id":"x"}],"has_more":true,"last_id":"y"}"#.as_slice(),
            br#"{"data":[{"id":"  "}],"has_more":false}"#.as_slice(),
            br#"{"data":[]}"#.as_slice(),
        ] {
            assert!(Catalog::default().add_page(malformed).is_err());
        }
        let mut catalog = Catalog::default();
        assert!(catalog.add_page(FIRST).unwrap());
        assert!(catalog.add_page(FIRST).is_err());
    }

    #[tokio::test]
    async fn loopback_reads_both_pages_with_claude_headers() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
            time::{Duration, timeout},
        };
        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}/v1/models", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                for (request_target, payload) in [
                    ("/v1/models?limit=100", FIRST),
                    ("/v1/models?limit=100&after_id=fixture%2Bone+%26%2F", LAST),
                ] {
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
                    assert!(request.starts_with(&format!("GET {request_target} HTTP/1.1\r\n")));
                    assert!(request.lines().any(|l| l.eq_ignore_ascii_case("x-api-key: synthetic-key")));
                    assert!(request.lines().any(|l| l.eq_ignore_ascii_case("anthropic-version: 2023-06-01")));
                    let headers = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", payload.len());
                    socket.write_all(headers.as_bytes()).await.unwrap();
                    socket.write_all(payload).await.unwrap();
                }
            });
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let models = list_models(&http, &endpoint, "synthetic-key").await.unwrap();
            server.await.unwrap();
            assert_eq!(models.into_iter().map(|m| m.id).collect::<Vec<_>>(), ["fixture+one &/", "fixture-two"]);
        }).await.unwrap();
    }
}
