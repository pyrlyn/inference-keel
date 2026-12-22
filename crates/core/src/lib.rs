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
}

/// Optional SDK capabilities, independent of the provider's brand or protocol.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Capability {
    TextStreaming,
    ModelDiscovery,
    ReasoningEffortDiscovery,
    ToolCalls,
    StructuredOutput,
    ResponseUsage,
    AccountUsage,
    AccountCost,
    OAuthSignIn,
}

/// Errors intentionally do not include credentials, prompts or provider response bodies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    InitializationFailed,
    Unsupported {
        provider: Provider,
        capability: Capability,
    },
    InvalidReportRange,
    InvalidReportCursor,
    MissingAdminCredential(Provider),
    InvalidModel,
    EmptyPrompt,
    RequestFailed(Provider),
    StreamFailed(Provider),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InitializationFailed => f.write_str("could not initialize the inference client"),
            Self::Unsupported {
                provider,
                capability,
            } => {
                write!(f, "{capability:?} is not implemented for {provider:?}")
            }
            Self::InvalidReportRange => f.write_str("report must cover 1–31 complete UTC days"),
            Self::InvalidReportCursor => f.write_str("invalid report page cursor"),
            Self::MissingAdminCredential(p) => {
                write!(f, "supply a separate reporting credential for {p:?}")
            }
            Self::InvalidModel => f.write_str("supply an unqualified model name, without spaces"),
            Self::EmptyPrompt => f.write_str("the prompt is empty"),
            Self::RequestFailed(p) => write!(f, "could not start the request to {p:?}"),
            Self::StreamFailed(p) => write!(f, "stream from {p:?} failed"),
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
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, Error>> + Send>>;

/// A stream of text deltas, not cumulative text.
pub type TextStream = Pin<Box<dyn Stream<Item = Result<String, Error>> + Send>>;

mod account;
pub use account::*;
