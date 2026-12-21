use inference_keel_core::{Error, ModelInfo, Provider};
use serde::Deserialize;

const PROVIDER: Provider = Provider::OpenAi;
const MAX_MODEL_LIST_BYTES: usize = 8 * 1024 * 1024;

#[derive(Deserialize)]
struct ModelList {
    object: ListType,
    data: Vec<WireModel>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum ListType {
    List,
}

#[derive(Deserialize)]
struct WireModel {
    id: String,
}

pub async fn list_models(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<ModelInfo>, Error> {
    if api_key.trim().is_empty() {
        return Err(Error::RequestFailed(PROVIDER));
    }
    let mut response = http
        .get(endpoint)
        .bearer_auth(api_key)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?;
    if !response.status().is_success()
        || response
            .content_length()
            .is_some_and(|len| len > MAX_MODEL_LIST_BYTES as u64)
    {
        return Err(Error::RequestFailed(PROVIDER));
    }

    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| Error::RequestFailed(PROVIDER))?
    {
        if chunk.len() > MAX_MODEL_LIST_BYTES - body.len() {
            return Err(Error::RequestFailed(PROVIDER));
        }
        body.extend_from_slice(&chunk);
    }
    decode(&body)
}

fn decode(payload: &[u8]) -> Result<Vec<ModelInfo>, Error> {
    let ModelList {
        object: ListType::List,
        data,
    } = serde_json::from_slice(payload).map_err(|_| Error::RequestFailed(PROVIDER))?;

    data.into_iter()
        .map(|model| {
            if model.id.trim().is_empty() {
                return Err(Error::RequestFailed(PROVIDER));
            }
            Ok(ModelInfo {
                id: model.id,
                // The native list does not disclose these common model fields.
                display_name: None,
                methods: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    async fn get_fixture(status: &str, body: &str) -> Result<Vec<ModelInfo>, Error> {
        let listen = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/v1/models", listen.local_addr().unwrap());
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let server = tokio::spawn(async move {
            let (mut socket, _) = listen.accept().await.unwrap();
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 1024];
                let count = socket.read(&mut chunk).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&chunk[..count]);
                assert!(request.len() <= 16 * 1024);
                if request.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let request = std::str::from_utf8(&request).unwrap();
            assert!(request.starts_with("GET /v1/models HTTP/1.1\r\n"));
            assert!(request.lines().any(|line| {
                let Some((name, value)) = line.split_once(':') else {
                    return false;
                };
                name.eq_ignore_ascii_case("authorization") && value.trim() == "Bearer fake-token"
            }));
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let result = list_models(&http, &endpoint, "fake-token").await;
        server.await.unwrap();
        result
    }

    #[tokio::test]
    async fn official_get_list_preserves_model_id_and_does_not_infer_methods() {
        let models = get_fixture(
            "200 OK",
            r#"{"object":"list","data":[{"id":"model-z","object":"model","owned_by":"test","created":123},{"id":"ft:model-a:example"}]}"#,
        )
        .await
        .unwrap();
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["model-z", "ft:model-a:example"]
        );
        assert!(
            models
                .iter()
                .all(|m| m.display_name.is_none() && m.methods.is_none())
        );
    }

    #[tokio::test]
    async fn rejects_http_failure_without_leaking_the_error_body() {
        assert!(matches!(
            get_fixture(
                "401 Unauthorized",
                r#"{"error":{"message":"private provider diagnostic"}}"#,
            )
            .await,
            Err(Error::RequestFailed(PROVIDER))
        ));
    }

    #[test]
    fn valid_empty_list_is_distinct_from_malformed_payload() {
        assert!(
            decode(br#"{"object":"list","data":[]}"#)
                .unwrap()
                .is_empty()
        );
        for payload in [
            r#"{"object":"list"}"#,
            r#"{"object":"model","data":[]}"#,
            r#"{"object":"list","data":[{"id":""}]}"#,
            r#"{"object":"list","data":[{"id":123}]}"#,
            r#"{"object":"list","data":[{}]}"#,
        ] {
            assert!(matches!(
                decode(payload.as_bytes()),
                Err(Error::RequestFailed(PROVIDER))
            ));
        }
    }
}
