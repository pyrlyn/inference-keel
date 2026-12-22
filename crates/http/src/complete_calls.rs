//! Bounded complete-object function proposals; provider-specific wire parsing stays native.
use crate::{MAX_FUNCTION_ARGUMENT_BYTES, MAX_FUNCTION_CALLS};
use inference_keel_core::{Error, FunctionCall, StreamEvent};
use serde_json::Value;
use std::collections::{HashSet, VecDeque};

pub struct CompleteCalls {
    allowed: HashSet<String>,
    ids: HashSet<String>,
    pending: Vec<FunctionCall>,
    bytes: usize,
    failure: Error,
    prefix: &'static str,
}
impl CompleteCalls {
    pub fn new(names: impl Iterator<Item = String>, failure: Error, prefix: &'static str) -> Self {
        Self {
            allowed: names.collect(),
            ids: HashSet::new(),
            pending: Vec::new(),
            bytes: 0,
            failure,
            prefix,
        }
    }
    pub fn push(&mut self, id: Option<String>, name: String, args: Value) -> Result<(), Error> {
        if self.pending.len() >= MAX_FUNCTION_CALLS
            || !self.allowed.contains(&name)
            || !args.is_object()
        {
            return Err(self.failure);
        }
        let arguments_json = args.to_string();
        self.bytes = self.bytes.saturating_add(arguments_json.len());
        if arguments_json.len() > MAX_FUNCTION_ARGUMENT_BYTES
            || self.bytes > 4 * MAX_FUNCTION_ARGUMENT_BYTES
        {
            return Err(self.failure);
        }
        let id = id.unwrap_or_else(|| format!("{}{}", self.prefix, self.pending.len()));
        if id.is_empty() || id.len() > 1024 || !self.ids.insert(id.clone()) {
            return Err(self.failure);
        }
        self.pending.push(FunctionCall {
            item_id: id.clone(),
            call_id: id,
            name,
            arguments_json,
        });
        Ok(())
    }
    pub fn into_calls(self) -> Vec<FunctionCall> {
        self.pending
    }
    pub fn finish(self) -> VecDeque<StreamEvent> {
        self.into_calls()
            .into_iter()
            .map(StreamEvent::ToolCall)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_core::Provider;
    use serde_json::json;

    #[test]
    fn complete_calls_enforce_individual_aggregate_and_count_bounds() {
        let failure = Error::StreamFailed(Provider::Ollama);
        let make = || CompleteCalls::new(["find".to_owned()].into_iter(), failure, "local-");
        let mut count = make();
        for _ in 0..MAX_FUNCTION_CALLS {
            count.push(None, "find".into(), json!({})).unwrap();
        }
        assert_eq!(count.push(None, "find".into(), json!({})), Err(failure));
        let mut size = make();
        assert_eq!(
            size.push(
                None,
                "find".into(),
                json!({"q":"x".repeat(MAX_FUNCTION_ARGUMENT_BYTES)})
            ),
            Err(failure)
        );
        let mut aggregate = make();
        let args = json!({"q":"x".repeat(MAX_FUNCTION_ARGUMENT_BYTES-16)});
        for _ in 0..4 {
            aggregate.push(None, "find".into(), args.clone()).unwrap();
        }
        assert_eq!(aggregate.push(None, "find".into(), args), Err(failure));
    }
}
