//! Shared bounded local tool-conversation contracts. Native wire mapping stays in adapters.
use inference_keel_core::{Error, FunctionCall, FunctionResult, ToolRequest, ToolTurn};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashSet;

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

/// Internal adapter state. Deliberately lacks Debug and serialization.
pub struct State {
    pub model: String,
    pub tools: Vec<Value>,
    pub history: Vec<Value>,
    pub turn: ToolTurn,
}

impl State {
    pub fn new(model: &str, tools: Vec<Value>, history: Vec<Value>, turn: ToolTurn) -> Self {
        Self {
            model: model.into(),
            tools,
            history,
            turn,
        }
    }
    pub fn commit(&mut self, history: Vec<Value>, turn: ToolTurn) -> &ToolTurn {
        self.history = history;
        self.turn = turn;
        &self.turn
    }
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
