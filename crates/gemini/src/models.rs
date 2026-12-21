//! Model discovery for the Gemini Developer API v1beta.
use inference_keel_core::{Error, ModelInfo, Provider};
use reqwest::{Client, Url, header::HeaderValue};
use serde::Deserialize;
use std::{collections::HashSet, future::Future};

const REQUEST_FAILED: Error = Error::RequestFailed(Provider::Gemini);
const MAX_PAGES: usize = 32;
const MAX_PAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_PAGE_TOKEN_BYTES: usize = 8192;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelPage {
    #[serde(default)]
    models: Vec<GoogleModel>,
    next_page_token: Option<String>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoogleModel {
    name: String,
    display_name: Option<String>,
    supported_generation_methods: Option<Vec<String>>,
}

fn models_url(endpoint: &str) -> Result<Url, Error> {
    let mut url = Url::parse(endpoint).map_err(|_| REQUEST_FAILED)?;
    let loopback_http = url.scheme() == "http"
        && matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if (url.scheme() != "https" && !loopback_http)
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(REQUEST_FAILED);
    }
    url.path_segments_mut()
        .map_err(|_| REQUEST_FAILED)?
        .pop_if_empty()
        .push("models");
    Ok(url)
}

// Keep this aligned with the model ID validator in Gemini chat_url.
fn normalize_model(model: GoogleModel) -> Result<ModelInfo, Error> {
    let Some(id) = model.name.strip_prefix("models/").filter(|id| {
        !id.is_empty()
            && *id != "."
            && *id != ".."
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    }) else {
        return Err(REQUEST_FAILED);
    };
    Ok(ModelInfo {
        id: id.to_owned(),
        display_name: model.display_name,
        methods: model.supported_generation_methods,
    })
}

async fn collect_catalog<F, Fut>(
    base: Url,
    page_limit: usize,
    mut fetch_page: F,
) -> Result<Vec<ModelInfo>, Error>
where
    F: FnMut(Url) -> Fut,
    Fut: Future<Output = Result<ModelPage, Error>>,
{
    let mut seen = HashSet::new();
    let mut token: Option<String> = None;
    let mut catalog = Vec::new();
    for _ in 0..page_limit {
        let mut page_url = base.clone();
        if let Some(token) = token.as_ref() {
            // The service returns an opaque token, not a next-page origin or URL.
            page_url.query_pairs_mut().append_pair("pageToken", token);
        }
        let page = fetch_page(page_url).await?;
        if page.error.is_some() {
            return Err(REQUEST_FAILED);
        }
        for model in page.models {
            catalog.push(normalize_model(model)?);
        }
        let Some(next) = page.next_page_token.filter(|s| !s.is_empty()) else {
            return Ok(catalog);
        };
        if next.len() > MAX_PAGE_TOKEN_BYTES || !seen.insert(next.clone()) {
            return Err(REQUEST_FAILED);
        }
        token = Some(next);
    }
    Err(REQUEST_FAILED)
}

/// List models from the version base (e.g. `https://generativelanguage.googleapis.com/v1beta`).
/// Removes exactly the `models/` resource prefix so IDs can be passed to the Gemini chat method.
/// Supply an HTTP client configured not to follow redirects: the key is scoped to this base URL.
pub async fn list_models(
    http: &Client,
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<ModelInfo>, Error> {
    let base = models_url(endpoint)?;
    let mut key = HeaderValue::from_str(api_key).map_err(|_| REQUEST_FAILED)?;
    if key.is_empty() {
        return Err(REQUEST_FAILED);
    }
    key.set_sensitive(true);
    collect_catalog(base, MAX_PAGES, |url| {
        let key = key.clone();
        async move {
            let mut response = http
                .get(url)
                .header("x-goog-api-key", key)
                .header("accept", "application/json")
                .send()
                .await
                .map_err(|_| REQUEST_FAILED)?;
            if !response.status().is_success()
                || response
                    .content_length()
                    .is_some_and(|size| size > MAX_PAGE_BYTES as u64)
            {
                return Err(REQUEST_FAILED);
            }
            let mut bytes = Vec::new();
            while let Some(chunk) = response.chunk().await.map_err(|_| REQUEST_FAILED)? {
                if chunk.len() > MAX_PAGE_BYTES.saturating_sub(bytes.len()) {
                    return Err(REQUEST_FAILED);
                }
                bytes.extend_from_slice(&chunk);
            }
            serde_json::from_slice(&bytes).map_err(|_| REQUEST_FAILED)
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::VecDeque, future::ready};

    const BASE: &str = "https://generativelanguage.googleapis.com/v1beta/";
    const FIRST: &str = r#"{"models":[{"name":"models/gemini-example","displayName":"Example","supportedGenerationMethods":["generateContent","countTokens"]}],"nextPageToken":"https://evil.example/?x=1&key=not-a-key"}"#;
    const LAST: &str = r#"{"models":[{"name":"models/embed-example"},{"name":"models/unavailable-example","supportedGenerationMethods":[]}],"nextPageToken":""}"#;

    #[tokio::test]
    async fn paginates_on_same_origin_and_preserves_optional_methods() {
        let base = models_url(BASE).unwrap();
        let mut pages = VecDeque::from([FIRST, LAST]);
        let mut urls = Vec::new();
        let models = collect_catalog(base, 2, |url| {
            urls.push(url);
            ready(serde_json::from_str(pages.pop_front().unwrap()).map_err(|_| REQUEST_FAILED))
        })
        .await
        .unwrap();
        assert_eq!(
            urls[0].as_str(),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        assert_eq!(urls[1].host_str(), urls[0].host_str());
        assert_eq!(
            urls[1].query_pairs().collect::<Vec<_>>(),
            [(
                "pageToken".into(),
                "https://evil.example/?x=1&key=not-a-key".into()
            )]
        );
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "gemini-example");
        assert_eq!(models[0].display_name.as_deref(), Some("Example"));
        assert_eq!(
            models[0].methods.as_ref().unwrap(),
            &["generateContent", "countTokens"]
        );
        assert_eq!(models[1].methods, None);
        assert_eq!(models[2].methods, Some(vec![]));
    }

    #[tokio::test]
    async fn rejects_truncated_and_cyclic_pagination_instead_of_returning_partial_rows() {
        for maximum in [1, 3] {
            let mut fetched = 0;
            let result = collect_catalog(models_url(BASE).unwrap(), maximum, |_| {
                fetched += 1;
                ready(serde_json::from_str(FIRST).map_err(|_| REQUEST_FAILED))
            })
            .await;
            assert!(matches!(result, Err(REQUEST_FAILED)));
            assert_eq!(fetched, maximum.min(2));
        }
    }

    #[tokio::test]
    async fn rejects_invalid_model_resources_and_error_envelopes() {
        for invalid in [
            r#"{"models":[{"name":"models/folder/model"}]}"#,
            r#"{"models":[{"name":"models/.."}]}"#,
            r#"{"models":[{"name":"tunedModels/foo"}]}"#,
            r#"{"models":[{"name":"models/"}]}"#,
            r#"{"error":{"message":"not forwarded"}}"#,
        ] {
            let result = collect_catalog(models_url(BASE).unwrap(), 2, |_| {
                ready(serde_json::from_str(invalid).map_err(|_| REQUEST_FAILED))
            })
            .await;
            assert!(matches!(result, Err(REQUEST_FAILED)));
        }
    }

    #[test]
    fn rejects_insecure_or_pre_authenticated_endpoint() {
        assert!(models_url("http://example.test/v1beta").is_err());
        assert!(models_url("https://example.test/v1beta?key=credential").is_err());
        assert!(models_url("https://credential@example.test/v1beta").is_err());
        assert!(models_url("http://127.0.0.1:8000/v1beta").is_ok());
    }
}
