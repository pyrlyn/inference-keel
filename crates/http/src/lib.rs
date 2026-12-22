#![forbid(unsafe_code)]
//! Framing only. A provider must determine which event proves completion.
use futures_util::{Stream, StreamExt, TryStreamExt, stream};
use inference_keel_core::{Error, Provider};
use std::io;
use tokio_util::{
    codec::{FramedRead, LinesCodec},
    io::StreamReader,
};

pub mod complete_calls;
pub mod conversation;

const MAX_EVENT_BYTES: usize = 1024 * 1024;

pub fn events(
    response: reqwest::Response,
    provider: Provider,
) -> impl Stream<Item = Result<String, Error>> + Send {
    parse(
        StreamReader::new(response.bytes_stream().map_err(io::Error::other)),
        provider,
    )
}

fn parse(
    input: impl tokio::io::AsyncRead + Send + Unpin,
    provider: Provider,
) -> impl Stream<Item = Result<String, Error>> + Send {
    let lines = FramedRead::new(input, LinesCodec::new_with_max_length(MAX_EVENT_BYTES));
    stream::try_unfold((lines, true), move |(mut lines, mut first)| async move {
        let mut payload = String::new();
        let mut has_data = false;
        while let Some(line) = lines.next().await {
            let line = line.map_err(|_| Error::StreamFailed(provider))?;
            let line = if first {
                first = false;
                line.strip_prefix('\u{feff}').unwrap_or(&line)
            } else {
                &line
            };
            if line.is_empty() {
                if has_data {
                    return Ok(Some((payload, (lines, first))));
                }
                continue;
            }
            let (field, data) = line.split_once(':').unwrap_or((line, ""));
            if field != "data" {
                continue;
            }
            let data = data.strip_prefix(' ').unwrap_or(data);
            if payload.len() + data.len() + usize::from(has_data) > MAX_EVENT_BYTES {
                return Err(Error::StreamFailed(provider));
            }
            if has_data {
                payload.push('\n');
            }
            payload.push_str(data);
            has_data = true;
        }
        // No event is dispatched for an unterminated block. The caller decides
        // whether EOF is an error by checking the provider's terminal event.
        Ok(None)
    })
}

/// Common function definition validation. Providers map the validated schema
/// onto their own native request fields.
pub const MAX_FUNCTION_CALLS: usize = 128;
pub const MAX_FUNCTION_ARGUMENT_BYTES: usize = 1024 * 1024;

pub fn function_schemas(
    tools: &[inference_keel_core::FunctionTool],
) -> Result<Vec<serde_json::Value>, Error> {
    let invalid = Error::InvalidToolDefinition;
    if tools.is_empty() || tools.len() > MAX_FUNCTION_CALLS {
        return Err(invalid);
    }
    let mut names = std::collections::HashSet::new();
    tools
        .iter()
        .map(|tool| {
            if tool.name.is_empty()
                || tool.name.len() > 64
                || !tool
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                || !names.insert(&tool.name)
            {
                return Err(invalid);
            }
            let schema: serde_json::Value =
                serde_json::from_str(&tool.parameters_json).map_err(|_| invalid)?;
            if schema.get("type").and_then(serde_json::Value::as_str) != Some("object") {
                return Err(invalid);
            }
            Ok(schema)
        })
        .collect()
}

/// Native OpenAI and Anthropic request wrappers both use { "effort": name }.
/// Model-level support is validated by the caller before constructing the wire object.
pub fn named_effort_json(
    provider: Provider,
    effort: &inference_keel_core::ReasoningEffort,
) -> Result<serde_json::Value, Error> {
    match effort {
        inference_keel_core::ReasoningEffort::Named(value) => {
            Ok(serde_json::json!({"effort":value}))
        }
        _ => Err(Error::InvalidReasoningEffort(provider)),
    }
}

/// Bounded JSON body for account reports. Never exposes provider error bodies.
pub async fn report_bytes(
    request: reqwest::RequestBuilder,
    provider: Provider,
) -> Result<Vec<u8>, Error> {
    const MAX_BYTES: usize = 8 * 1024 * 1024;
    let failure = Error::RequestFailed(provider);
    let mut response = request.send().await.map_err(|_| failure)?;
    if !response.status().is_success()
        || response
            .content_length()
            .is_some_and(|n| n > MAX_BYTES as u64)
    {
        return Err(failure);
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| failure)? {
        if chunk.len() > MAX_BYTES - bytes.len() {
            return Err(failure);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    async fn decode(input: &[u8]) -> Vec<Result<String, Error>> {
        parse(Cursor::new(input), Provider::OpenAi).collect().await
    }

    #[tokio::test]
    async fn handles_comments_bom_crlf_and_multiline_data() {
        assert_eq!(
            decode(b"\xef\xbb\xbf: keepalive\r\nevent: example\r\ndata: first\r\ndata:  second\r\n\r\ndata: third\n\n").await,
            [Ok("first\n second".to_owned()), Ok("third".to_owned())]
        );
    }

    #[tokio::test]
    async fn does_not_emit_unterminated_block() {
        assert_eq!(
            decode(b"data: ok\n\ndata: incomplete\n").await,
            [Ok("ok".to_owned())]
        );
    }

    #[tokio::test]
    async fn rejects_oversized_aggregate_even_when_lines_fit() {
        let payload = "x".repeat(MAX_EVENT_BYTES / 2);
        let raw = format!("data: {payload}\ndata: {payload}\n\n");
        assert_eq!(
            decode(raw.as_bytes()).await,
            [Err(Error::StreamFailed(Provider::OpenAi))]
        );
    }
}
