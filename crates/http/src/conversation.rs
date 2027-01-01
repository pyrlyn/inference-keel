//! Shared bounded local tool-conversation contracts. Native wire mapping stays in adapters.
use inference_keel_core::{Error, FunctionCall, FunctionResult, ToolRequest, ToolTurn};
use serde::Serialize;
use serde_json::Value;
use std::{collections::HashSet, num::NonZeroU32};

pub const LIMIT: usize = 4 * 1024 * 1024;

pub fn validate_input(input: ToolRequest<'_>) -> Result<(), Error> {
    if input.prompt.trim().is_empty() {
        return Err(Error::EmptyPrompt);
    }
    let tool_bytes = input.tools.iter().fold(0usize, |sum, tool| {
        sum.saturating_add(tool.name.len())
            .saturating_add(tool.description.len())
            .saturating_add(tool.parameters_json.len())
    });
    if input
        .prompt
        .len()
        .saturating_add(input.model.len())
        .saturating_add(tool_bytes)
        > LIMIT
    {
        return Err(Error::ToolContextTooLarge);
    }
    Ok(())
}

pub fn ordered_results<'a>(
    calls: &[FunctionCall],
    results: &'a [FunctionResult],
) -> Result<Vec<&'a FunctionResult>, Error> {
    if calls.is_empty() || calls.len() != results.len() {
        return Err(Error::InvalidToolResults);
    }
    let mut total = 0usize;
    let mut seen = HashSet::new();
    for result in results {
        if !seen.insert(result.call_id.as_str()) {
            return Err(Error::InvalidToolResults);
        }
        total = total
            .saturating_add(result.output.len())
            .saturating_add(result.call_id.len());
        if total > LIMIT {
            return Err(Error::ToolContextTooLarge);
        }
    }
    calls
        .iter()
        .map(|call| {
            results
                .iter()
                .find(|r| r.call_id == call.call_id)
                .ok_or(Error::InvalidToolResults)
        })
        .collect()
}

/// A native replay protocol. Implementations own their wire schema and
/// response validation; the shared conversation owns transactional history.
pub trait Protocol {
    fn definitions(tools: &[inference_keel_core::FunctionTool]) -> Result<Vec<Value>, Error>;

    fn initial_history(prompt: &str) -> Vec<Value> {
        vec![serde_json::json!({"role":"user","content":prompt})]
    }

    fn append_results(history: &mut Vec<Value>, results: &[&FunctionResult]);

    const PROVIDER: inference_keel_core::Provider;

    fn body(
        model: &str,
        tools: &[Value],
        history: &[Value],
        max_output_tokens: Option<NonZeroU32>,
    ) -> Result<Vec<u8>, Error>;

    fn authenticated_request(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Result<reqwest::RequestBuilder, Error>;

    fn apply_response(
        bytes: &[u8],
        tools: &[Value],
        history: &mut Vec<Value>,
    ) -> Result<ToolTurn, Error>;
}

/// Private, bounded local replay state. Deliberately lacks Debug, serde,
/// raw-history access and credential fields.
pub struct Conversation<P> {
    model: String,
    tools: Vec<Value>,
    history: Vec<Value>,
    max_output_tokens: Option<NonZeroU32>,
    turn: ToolTurn,
    protocol: std::marker::PhantomData<P>,
}

impl<P: Protocol> Conversation<P> {
    /// Every later turn keeps the `max_output_tokens` given here.
    pub async fn start(
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        input: ToolRequest<'_>,
        max_output_tokens: Option<NonZeroU32>,
    ) -> Result<Self, Error> {
        validate_input(input)?;
        let tools = P::definitions(input.tools)?;
        let history = P::initial_history(input.prompt);
        let (history, turn) = send_turn::<P>(
            http,
            endpoint,
            api_key,
            input.model,
            &tools,
            history,
            max_output_tokens,
        )
        .await?;
        Ok(Self {
            model: input.model.into(),
            tools,
            history,
            max_output_tokens,
            turn,
            protocol: std::marker::PhantomData,
        })
    }

    pub fn turn(&self) -> &ToolTurn {
        &self.turn
    }

    pub async fn submit(
        &mut self,
        http: &reqwest::Client,
        endpoint: &str,
        api_key: &str,
        results: &[FunctionResult],
    ) -> Result<&ToolTurn, Error> {
        let ordered = ordered_results(&self.turn.calls, results)?;
        let mut history = self.history.clone();
        P::append_results(&mut history, &ordered);
        let (history, turn) = send_turn::<P>(
            http,
            endpoint,
            api_key,
            &self.model,
            &self.tools,
            history,
            self.max_output_tokens,
        )
        .await?;
        self.history = history;
        self.turn = turn;
        Ok(&self.turn)
    }
}

async fn send_turn<P: Protocol>(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    tools: &[Value],
    mut history: Vec<Value>,
    max_output_tokens: Option<NonZeroU32>,
) -> Result<(Vec<Value>, ToolTurn), Error> {
    let request = P::authenticated_request(http, endpoint, api_key, model)?
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(P::body(model, tools, &history, max_output_tokens)?);
    let bytes = super::report_bytes(request, P::PROVIDER).await?;
    let turn = P::apply_response(&bytes, tools, &mut history)?;
    // Bound retained context as well as transmitted bytes.
    P::body(model, tools, &history, max_output_tokens)?;
    Ok((history, turn))
}

pub fn bounded_json(value: &impl Serialize) -> Result<Vec<u8>, Error> {
    // Reject before growing the serialized buffer beyond the configured limit.
    struct Bounded(Vec<u8>);
    impl std::io::Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > LIMIT - self.0.len() {
                return Err(std::io::Error::other("context too large"));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut buffer = Bounded(Vec::new());
    serde_json::to_writer(&mut buffer, value).map_err(|_| Error::ToolContextTooLarge)?;
    Ok(buffer.0)
}
