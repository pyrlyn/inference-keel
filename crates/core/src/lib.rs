#![forbid(unsafe_code)]
//! Provider-neutral SDK contracts; no HTTP dependencies.

use futures_core::Stream;
use std::{fmt, pin::Pin};

/// The selected service, never inferred from the model name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Provider {
    OpenAi,
    Anthropic,
    Gemini,
    Ollama,
    OllamaCloud,
}

/// Optional SDK capabilities, independent of the provider's brand or protocol.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Capability {
    TextStreaming,
    ModelDiscovery,
    ReasoningEffortDiscovery,
    ReasoningEffort,
    ToolCalls,
    ToolResults,
    StructuredOutput,
    ResponseUsage,
    AccountUsage,
    AccountCost,
    RelativeAccountUsage,
    CreditBalance,
    OAuthSignIn,
}

/// Errors intentionally do not include credentials, prompts or provider response bodies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    InitializationFailed,
    /// The key or endpoint supplied for this provider cannot be used.
    InvalidConfiguration(Provider),
    Unsupported {
        provider: Provider,
        capability: Capability,
    },
    InvalidReasoningEffort(Provider),
    InvalidReportRange,
    InvalidReportCursor,
    MissingAdminCredential(Provider),
    MissingCloudCredential(Provider),
    InvalidToolDefinition,
    InvalidToolResults,
    ToolContextTooLarge,
    InvalidModel,
    EmptyPrompt,
    RequestFailed(Provider),
    StreamFailed(Provider),
    /// The answer is cut: the model reached the output limit or the end of its context window.
    /// A stream yields the text it received and the usage before this error, never a tool call.
    OutputLimitReached(Provider),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InitializationFailed => f.write_str("could not initialize the inference client"),
            Self::InvalidConfiguration(p) => {
                write!(f, "supply a usable key and a secure endpoint for {p:?}")
            }
            Self::Unsupported {
                provider,
                capability,
            } => {
                write!(f, "{capability:?} is not implemented for {provider:?}")
            }
            Self::InvalidReasoningEffort(p) => {
                write!(f, "unsupported reasoning effort value for {p:?}")
            }
            Self::InvalidReportRange => f.write_str("report must cover 1–31 complete UTC days"),
            Self::InvalidReportCursor => f.write_str("invalid report page cursor"),
            Self::MissingAdminCredential(p) => {
                write!(f, "supply a separate reporting credential for {p:?}")
            }
            Self::MissingCloudCredential(p) => {
                write!(f, "supply an explicit cloud credential for {p:?}")
            }
            Self::InvalidToolResults => {
                f.write_str("provide exactly one result per pending function call")
            }
            Self::ToolContextTooLarge => {
                f.write_str("tool conversation exceeds the SDK context limit")
            }
            Self::InvalidToolDefinition => {
                f.write_str("invalid or duplicate function tool definition")
            }
            Self::InvalidModel => f.write_str("supply an unqualified model name, without spaces"),
            Self::EmptyPrompt => f.write_str("the prompt is empty"),
            Self::RequestFailed(p) => write!(f, "could not start the request to {p:?}"),
            Self::StreamFailed(p) => write!(f, "stream from {p:?} failed"),
            Self::OutputLimitReached(p) => {
                write!(f, "the answer from {p:?} reached the output token limit")
            }
        }
    }
}

impl std::error::Error for Error {}

/// A model visible via the selected provider and credentials.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: Option<String>,
    /// Provider-reported method names. None means the endpoint didn't report them.
    pub methods: Option<Vec<String>>,
}

/// A provider-native reasoning control, not an interchangeable token budget.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ReasoningEffort {
    Named(String),
    Toggle(bool),
}

/// Allowed values and the provider's declared default, when available.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReasoningEfforts {
    pub values: Vec<ReasoningEffort>,
    pub default: Option<ReasoningEffort>,
}

/// Final usage reported for one response, not account billing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

/// Events exposed by the provider-neutral streaming API.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StreamEvent {
    TextDelta(String),
    Usage(TokenUsage),
    /// A function call proposed by a successfully completed response.
    ToolCall(FunctionCall),
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, Error>> + Send>>;

/// A stream of text deltas, not cumulative text.
pub type TextStream = Pin<Box<dyn Stream<Item = Result<String, Error>> + Send>>;

mod tools;
pub use tools::*;

mod cloud_account;
pub use cloud_account::*;

mod account;
pub use account::*;

/// Validate a selected value against an exact model's advertised profile.
pub fn validate_reasoning_effort(
    provider: Provider,
    profile: Option<&ReasoningEfforts>,
    selected: &ReasoningEffort,
) -> Result<(), Error> {
    let profile = profile
        .filter(|p| !p.values.is_empty())
        .ok_or(Error::Unsupported {
            provider,
            capability: Capability::ReasoningEffort,
        })?;
    if profile.values.contains(selected) {
        Ok(())
    } else {
        Err(Error::InvalidReasoningEffort(provider))
    }
}

#[cfg(test)]
mod effort_tests {
    use super::*;

    #[test]
    fn missing_empty_invalid_and_exact_profiles_are_distinct() {
        let provider = Provider::Ollama;
        let selected = ReasoningEffort::Toggle(false);
        let expected = Err(Error::Unsupported {
            provider,
            capability: Capability::ReasoningEffort,
        });
        assert_eq!(
            validate_reasoning_effort(provider, None, &selected),
            expected
        );
        let mut profile = ReasoningEfforts {
            values: vec![],
            default: None,
        };
        assert_eq!(
            validate_reasoning_effort(provider, Some(&profile), &selected),
            expected
        );
        profile.values.push(ReasoningEffort::Named("false".into()));
        assert_eq!(
            validate_reasoning_effort(provider, Some(&profile), &selected),
            Err(Error::InvalidReasoningEffort(provider))
        );
        profile.values.push(selected.clone());
        assert_eq!(
            validate_reasoning_effort(provider, Some(&profile), &selected),
            Ok(())
        );
    }
}
