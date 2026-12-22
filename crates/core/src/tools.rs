/// A caller-defined function. The SDK does not execute it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FunctionTool {
    pub name: String,
    pub description: String,
    /// JSON Schema object encoded as JSON; provider-specific constraints apply.
    pub parameters_json: String,
    /// Explicit strict parameter generation preference.
    pub strict: bool,
}

/// A single inference request with caller-supplied function definitions.
#[derive(Clone, Copy, Debug)]
pub struct ToolRequest<'a> {
    pub model: &'a str,
    pub prompt: &'a str,
    pub tools: &'a [FunctionTool],
}

/// An untrusted function proposal, emitted only after successful stream completion.
/// The application must separately authorize and validate arguments before execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FunctionCall {
    /// Provider call identifier used for result correlation (not the output item ID).
    pub call_id: String,
    pub item_id: String,
    pub name: String,
    /// Complete JSON object text, not independently schema-validated.
    pub arguments_json: String,
}
