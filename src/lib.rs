#![forbid(unsafe_code)]
//! Opt-in, native Rust inference adapters behind one provider-neutral client.

pub use inference_keel_core::{
    AccountCostRow, AccountUsageRow, Capability, CloudCreditBalance, CloudPeriod, CloudUsageBucket,
    CloudUsageGranularity, CloudUsageMetrics, CloudUsageRange, CloudUsageReport, CloudUsageScope,
    CurrencyUnit, Error, EventStream, FunctionCall, FunctionResult, FunctionTool,
    IncludedCloudBalance, LegacyLimit, ModelInfo, Provider, ReasoningEffort, ReasoningEfforts,
    ReportPage, ReportRange, ReportedAmount, StreamEvent, TextStream, TokenUsage, ToolRequest,
    ToolTurn,
};

mod config;
pub use config::ProviderConfig;

use futures_util::StreamExt;
use std::num::NonZeroU32;

/// Opaque, completed-turn conversation. Raw output items and credentials are
/// never exposed or persisted. Only enabled adapters can construct one.
pub struct ToolConversation {
    inner: ConversationAdapter,
}

enum ConversationAdapter {
    #[cfg(feature = "openai")]
    OpenAi(inference_keel_openai::conversation::Conversation),
    #[cfg(feature = "anthropic")]
    Anthropic(inference_keel_anthropic::conversation::Conversation),
    #[cfg(feature = "gemini")]
    Gemini(inference_keel_gemini::conversation::Conversation),
    #[cfg(feature = "ollama")]
    Ollama(inference_keel_ollama::conversation::Conversation),
}

impl ToolConversation {
    pub fn turn(&self) -> &ToolTurn {
        match self.inner {
            #[cfg(feature = "openai")]
            ConversationAdapter::OpenAi(ref conversation) => conversation.turn(),
            #[cfg(feature = "anthropic")]
            ConversationAdapter::Anthropic(ref conversation) => conversation.turn(),
            #[cfg(feature = "gemini")]
            ConversationAdapter::Gemini(ref conversation) => conversation.turn(),
            #[cfg(feature = "ollama")]
            ConversationAdapter::Ollama(ref conversation) => conversation.turn(),
        }
    }
}

/// A clone shares the connections of the original and can have its own output limit.
#[derive(Clone)]
pub struct Client {
    #[cfg(any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "ollama-cloud"
    ))]
    cloud: reqwest::Client,
    #[cfg(feature = "ollama")]
    ollama: reqwest::Client,
    providers: Vec<(Provider, ProviderConfig)>,
    max_output_tokens: Option<NonZeroU32>,
}

/// Shows which providers are configured, never a key.
impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("providers", &self.providers)
            .finish_non_exhaustive()
    }
}

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama-cloud"
))]
fn cloud_client(builder: reqwest::ClientBuilder) -> Result<reqwest::Client, Error> {
    builder
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .read_timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|_| Error::InitializationFailed)
}

impl Client {
    /// Every provider starts at its official endpoint and reads its inference
    /// key from the environment. Use [`Client::with_provider`] to supply either.
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            #[cfg(any(
                feature = "openai",
                feature = "anthropic",
                feature = "gemini",
                feature = "ollama-cloud"
            ))]
            cloud: cloud_client(reqwest::Client::builder())?,
            #[cfg(feature = "ollama")]
            ollama: inference_keel_ollama::client()?,
            providers: Vec::new(),
            max_output_tokens: None,
        })
    }

    /// Replaces one provider's key and endpoint, the environment included.
    /// The configuration is checked here, so no request is made with an unsafe
    /// endpoint. Account reports always use the official endpoints.
    pub fn with_provider(
        mut self,
        provider: Provider,
        config: ProviderConfig,
    ) -> Result<Self, Error> {
        self.require(provider, Capability::TextStreaming)?;
        let config = config.validated(provider)?;
        self.providers.retain(|(known, _)| *known != provider);
        self.providers.push((provider, config));
        Ok(self)
    }

    #[cfg(any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "ollama"
    ))]
    fn configured(&self, provider: Provider) -> Option<&ProviderConfig> {
        self.providers
            .iter()
            .find_map(|(known, config)| (*known == provider).then_some(config))
    }

    #[cfg(any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "ollama"
    ))]
    fn url(&self, provider: Provider, path: &str) -> String {
        let official = match provider {
            Provider::OpenAi => "https://api.openai.com/v1",
            Provider::Anthropic => "https://api.anthropic.com/v1",
            Provider::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            _ => "http://127.0.0.1:11434",
        };
        let base = self.configured(provider).and_then(ProviderConfig::base);
        format!("{}{path}", base.unwrap_or(official))
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    fn http(&self, provider: Provider) -> &reqwest::Client {
        self.configured(provider)
            .and_then(ProviderConfig::direct_client)
            .unwrap_or(&self.cloud)
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    fn key(&self, provider: Provider) -> Result<String, Error> {
        match self.configured(provider) {
            Some(config) => config.key(provider),
            None => config::environment_key(provider),
        }
    }

    /// Sets the most output tokens a model may generate for one answer; reasoning tokens count
    /// where the provider counts them. A tool conversation keeps the limit it was started with.
    ///
    /// Without it Anthropic, which requires a limit, gets 1024, and the other providers apply
    /// their own default. An answer that reaches a limit, set here or not, ends with
    /// [`Error::OutputLimitReached`].
    #[must_use]
    pub fn with_max_output_tokens(mut self, limit: NonZeroU32) -> Self {
        self.max_output_tokens = Some(limit);
        self
    }

    /// The limit set with [`Self::with_max_output_tokens`].
    pub fn max_output_tokens(&self) -> Option<NonZeroU32> {
        self.max_output_tokens
    }

    /// Reports features implemented in this build, not live model, quota or credential status.
    pub fn supports(&self, provider: Provider, capability: Capability) -> bool {
        if provider == Provider::OllamaCloud {
            return cfg!(feature = "ollama-cloud")
                && matches!(
                    capability,
                    Capability::RelativeAccountUsage | Capability::CreditBalance
                );
        }
        if matches!(
            capability,
            Capability::AccountUsage | Capability::AccountCost
        ) {
            return (provider == Provider::OpenAi && cfg!(feature = "account-openai"))
                || (provider == Provider::Anthropic && cfg!(feature = "account-anthropic"));
        }
        if matches!(capability, Capability::ToolCalls | Capability::ToolResults) {
            return (provider == Provider::OpenAi && cfg!(feature = "openai"))
                || (provider == Provider::Anthropic && cfg!(feature = "anthropic"))
                || (provider == Provider::Gemini && cfg!(feature = "gemini"))
                || (provider == Provider::Ollama && cfg!(feature = "ollama"));
        }
        let enabled = (provider == Provider::Ollama && cfg!(feature = "ollama"))
            || (provider == Provider::OpenAi && cfg!(feature = "openai"))
            || (provider == Provider::Anthropic && cfg!(feature = "anthropic"))
            || (provider == Provider::Gemini && cfg!(feature = "gemini"));
        enabled
            && matches!(
                capability,
                Capability::TextStreaming
                    | Capability::ResponseUsage
                    | Capability::ModelDiscovery
                    | Capability::ReasoningEffortDiscovery
                    | Capability::ReasoningEffort
            )
    }

    pub fn require(&self, provider: Provider, capability: Capability) -> Result<(), Error> {
        if self.supports(provider, capability) {
            Ok(())
        } else {
            Err(Error::Unsupported {
                provider,
                capability,
            })
        }
    }

    /// Fetch a daily organization usage page with an explicit reporting credential.
    /// Never reads or falls back to inference credentials.
    pub async fn account_usage(
        &self,
        provider: Provider,
        #[allow(unused_variables)] admin_key: &str,
        #[allow(unused_variables)] range: ReportRange,
        #[allow(unused_variables)] cursor: Option<&str>,
    ) -> Result<ReportPage<AccountUsageRow>, Error> {
        self.require(provider, Capability::AccountUsage)?;
        match provider {
            #[cfg(feature = "account-openai")]
            Provider::OpenAi => {
                inference_keel_openai::account::usage(
                    &self.cloud,
                    "https://api.openai.com/v1/organization/usage/completions",
                    admin_key,
                    range,
                    cursor,
                )
                .await
            }
            #[cfg(feature = "account-anthropic")]
            Provider::Anthropic => {
                inference_keel_anthropic::account::usage(
                    &self.cloud,
                    "https://api.anthropic.com/v1/organizations/analytics/usage",
                    admin_key,
                    range,
                    cursor,
                )
                .await
            }
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::AccountUsage,
            }),
        }
    }
    /// Fetch a daily organization cost page, independent of token usage.
    pub async fn account_cost(
        &self,
        provider: Provider,
        #[allow(unused_variables)] admin_key: &str,
        #[allow(unused_variables)] range: ReportRange,
        #[allow(unused_variables)] cursor: Option<&str>,
    ) -> Result<ReportPage<AccountCostRow>, Error> {
        self.require(provider, Capability::AccountCost)?;
        match provider {
            #[cfg(feature = "account-openai")]
            Provider::OpenAi => {
                inference_keel_openai::account::costs(
                    &self.cloud,
                    "https://api.openai.com/v1/organization/costs",
                    admin_key,
                    range,
                    cursor,
                )
                .await
            }
            #[cfg(feature = "account-anthropic")]
            Provider::Anthropic => {
                inference_keel_anthropic::account::costs(
                    &self.cloud,
                    "https://api.anthropic.com/v1/organizations/analytics/cost",
                    admin_key,
                    range,
                    cursor,
                )
                .await
            }
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::AccountCost,
            }),
        }
    }

    /// Read hosted Ollama usage using an explicit cloud API key. This does
    /// not contact the local daemon and never enables paid generation.
    pub async fn ollama_cloud_usage(
        &self,
        #[allow(unused_variables)] api_key: &str,
        #[allow(unused_variables)] range: CloudUsageRange,
        #[allow(unused_variables)] scope: CloudUsageScope,
    ) -> Result<CloudUsageReport, Error> {
        self.require(Provider::OllamaCloud, Capability::RelativeAccountUsage)?;
        #[cfg(feature = "ollama-cloud")]
        return inference_keel_ollama_cloud::usage(&self.cloud, api_key, range, scope).await;
        #[cfg(not(feature = "ollama-cloud"))]
        Err(Error::Unsupported {
            provider: Provider::OllamaCloud,
            capability: Capability::RelativeAccountUsage,
        })
    }

    /// Read remaining hosted Ollama credits with a caller-supplied API key.
    pub async fn ollama_cloud_balance(
        &self,
        #[allow(unused_variables)] api_key: &str,
    ) -> Result<CloudCreditBalance, Error> {
        self.require(Provider::OllamaCloud, Capability::CreditBalance)?;
        #[cfg(feature = "ollama-cloud")]
        return inference_keel_ollama_cloud::balance(&self.cloud, api_key).await;
        #[cfg(not(feature = "ollama-cloud"))]
        Err(Error::Unsupported {
            provider: Provider::OllamaCloud,
            capability: Capability::CreditBalance,
        })
    }

    /// Lists models visible to the caller through the provider's official API.
    pub async fn list_models(&self, provider: Provider) -> Result<Vec<ModelInfo>, Error> {
        self.require(provider, Capability::ModelDiscovery)?;
        match provider {
            #[cfg(feature = "ollama")]
            Provider::Ollama => {
                inference_keel_ollama::list_models(
                    &self.ollama,
                    &self.url(Provider::Ollama, "/api/tags"),
                )
                .await
            }
            #[cfg(feature = "openai")]
            Provider::OpenAi => {
                inference_keel_openai::list_models(
                    self.http(Provider::OpenAi),
                    &self.url(Provider::OpenAi, "/models"),
                    &self.key(provider)?,
                )
                .await
            }
            #[cfg(feature = "anthropic")]
            Provider::Anthropic => {
                inference_keel_anthropic::list_models(
                    self.http(Provider::Anthropic),
                    &self.url(Provider::Anthropic, "/models"),
                    &self.key(provider)?,
                )
                .await
            }
            #[cfg(feature = "gemini")]
            Provider::Gemini => {
                inference_keel_gemini::list_models(
                    self.http(Provider::Gemini),
                    &self.url(Provider::Gemini, ""),
                    &self.key(provider)?,
                )
                .await
            }
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::ModelDiscovery,
            }),
        }
    }

    /// Exact native effort values from provider metadata or verified docs.
    /// None means no verified profile; an empty list means explicitly unsupported.
    pub async fn reasoning_efforts(
        &self,
        provider: Provider,
        model: &str,
    ) -> Result<Option<ReasoningEfforts>, Error> {
        self.require(provider, Capability::ReasoningEffortDiscovery)?;
        validate_model(model)?;
        match provider {
            #[cfg(feature = "anthropic")]
            Provider::Anthropic => {
                inference_keel_anthropic::model_efforts(
                    self.http(Provider::Anthropic),
                    &self.url(Provider::Anthropic, "/models"),
                    &self.key(provider)?,
                    model,
                )
                .await
            }
            #[cfg(feature = "gemini")]
            Provider::Gemini => Ok(inference_keel_gemini::reasoning_efforts(model)),
            #[cfg(feature = "openai")]
            Provider::OpenAi => Ok(inference_keel_openai::reasoning_efforts(model)),
            #[cfg(feature = "ollama")]
            Provider::Ollama => {
                inference_keel_ollama::reasoning_efforts(
                    &self.ollama,
                    &self.url(Provider::Ollama, "/api/show"),
                    model,
                )
                .await
            }
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::ReasoningEffortDiscovery,
            }),
        }
    }

    pub async fn stream_text(
        &self,
        provider: Provider,
        model: &str,
        prompt: &str,
    ) -> Result<TextStream, Error> {
        let events = self.stream(provider, model, prompt).await?;
        Ok(Box::pin(events.filter_map(|event| async move {
            match event {
                Ok(StreamEvent::TextDelta(text)) => Some(Ok(text)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            }
        })))
    }

    /// Propose function calls without executing them. Cloud keys are explicit; local Ollama never receives one.
    pub async fn stream_with_tools(
        &self,
        provider: Provider,
        #[allow(unused_variables)] api_key: &str,
        request: ToolRequest<'_>,
    ) -> Result<EventStream, Error> {
        self.require(provider, Capability::ToolCalls)?;
        validate_model(request.model)?;
        if request.prompt.trim().is_empty() {
            return Err(Error::EmptyPrompt);
        }
        match provider {
            #[cfg(feature = "openai")]
            Provider::OpenAi => {
                inference_keel_openai::stream_with_tools(
                    self.http(Provider::OpenAi),
                    &self.url(Provider::OpenAi, "/responses"),
                    api_key,
                    request,
                    self.max_output_tokens,
                )
                .await
            }
            #[cfg(feature = "anthropic")]
            Provider::Anthropic => {
                inference_keel_anthropic::stream_with_tools(
                    self.http(Provider::Anthropic),
                    &self.url(Provider::Anthropic, "/messages"),
                    api_key,
                    request,
                    self.max_output_tokens,
                )
                .await
            }
            #[cfg(feature = "gemini")]
            Provider::Gemini => {
                inference_keel_gemini::stream_with_tools(
                    self.http(Provider::Gemini),
                    &self.url(Provider::Gemini, ""),
                    api_key,
                    request,
                    self.max_output_tokens,
                )
                .await
            }
            #[cfg(feature = "ollama")]
            Provider::Ollama => {
                inference_keel_ollama::stream_with_tools(
                    &self.ollama,
                    &self.url(Provider::Ollama, "/api/chat"),
                    request,
                    self.max_output_tokens,
                )
                .await
            }
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::ToolCalls,
            }),
        }
    }

    /// Starts a stateless, non-streaming function-call conversation.
    pub async fn start_tool_conversation(
        &self,
        provider: Provider,
        #[allow(unused_variables)] api_key: &str,
        request: ToolRequest<'_>,
    ) -> Result<ToolConversation, Error> {
        self.require(provider, Capability::ToolResults)?;
        validate_model(request.model)?;
        #[cfg(any(
            feature = "openai",
            feature = "anthropic",
            feature = "gemini",
            feature = "ollama"
        ))]
        {
            let inner = match provider {
                #[cfg(feature = "openai")]
                Provider::OpenAi => ConversationAdapter::OpenAi(
                    inference_keel_openai::conversation::Conversation::start(
                        self.http(Provider::OpenAi),
                        &self.url(Provider::OpenAi, "/responses"),
                        api_key,
                        request,
                        self.max_output_tokens,
                    )
                    .await?,
                ),
                #[cfg(feature = "anthropic")]
                Provider::Anthropic => ConversationAdapter::Anthropic(
                    inference_keel_anthropic::conversation::Conversation::start(
                        self.http(Provider::Anthropic),
                        &self.url(Provider::Anthropic, "/messages"),
                        api_key,
                        request,
                        self.max_output_tokens,
                    )
                    .await?,
                ),
                #[cfg(feature = "gemini")]
                Provider::Gemini => ConversationAdapter::Gemini(
                    inference_keel_gemini::conversation::Conversation::start(
                        self.http(Provider::Gemini),
                        &self.url(Provider::Gemini, ""),
                        api_key,
                        request,
                        self.max_output_tokens,
                    )
                    .await?,
                ),
                #[cfg(feature = "ollama")]
                Provider::Ollama => ConversationAdapter::Ollama(
                    inference_keel_ollama::conversation::Conversation::start(
                        &self.ollama,
                        &self.url(Provider::Ollama, "/api/chat"),
                        "",
                        request,
                        self.max_output_tokens,
                    )
                    .await?,
                ),
                _ => {
                    return Err(Error::Unsupported {
                        provider,
                        capability: Capability::ToolResults,
                    });
                }
            };
            Ok(ToolConversation { inner })
        }
        #[cfg(not(any(
            feature = "openai",
            feature = "anthropic",
            feature = "gemini",
            feature = "ollama"
        )))]
        Err(Error::Unsupported {
            provider,
            capability: Capability::ToolResults,
        })
    }

    /// Submits explicitly authorized results; never runs a function.
    pub async fn submit_tool_results<'a>(
        &self,
        #[allow(unused_variables)] conversation: &'a mut ToolConversation,
        #[allow(unused_variables)] api_key: &str,
        #[allow(unused_variables)] results: &[FunctionResult],
    ) -> Result<&'a ToolTurn, Error> {
        match &mut conversation.inner {
            #[cfg(feature = "openai")]
            ConversationAdapter::OpenAi(conversation) => {
                conversation
                    .submit(
                        self.http(Provider::OpenAi),
                        &self.url(Provider::OpenAi, "/responses"),
                        api_key,
                        results,
                    )
                    .await
            }
            #[cfg(feature = "anthropic")]
            ConversationAdapter::Anthropic(conversation) => {
                conversation
                    .submit(
                        self.http(Provider::Anthropic),
                        &self.url(Provider::Anthropic, "/messages"),
                        api_key,
                        results,
                    )
                    .await
            }
            #[cfg(feature = "gemini")]
            ConversationAdapter::Gemini(conversation) => {
                conversation
                    .submit(
                        self.http(Provider::Gemini),
                        &self.url(Provider::Gemini, ""),
                        api_key,
                        results,
                    )
                    .await
            }
            #[cfg(feature = "ollama")]
            ConversationAdapter::Ollama(conversation) => {
                conversation
                    .submit(
                        &self.ollama,
                        &self.url(Provider::Ollama, "/api/chat"),
                        "",
                        results,
                    )
                    .await
            }
            #[cfg(not(any(
                feature = "openai",
                feature = "anthropic",
                feature = "gemini",
                feature = "ollama"
            )))]
            _ => unreachable!("there is no enabled tool conversation adapter"),
        }
    }

    /// Streams data only to the chosen provider, never falling back to another service.
    pub async fn stream(
        &self,
        provider: Provider,
        model: &str,
        prompt: &str,
    ) -> Result<EventStream, Error> {
        self.stream_inner(provider, model, prompt, None).await
    }

    /// Streams with an explicit model-native reasoning effort.
    pub async fn stream_with_effort(
        &self,
        provider: Provider,
        model: &str,
        prompt: &str,
        effort: &ReasoningEffort,
    ) -> Result<EventStream, Error> {
        self.require(provider, Capability::ReasoningEffort)?;
        validate_model(model)?;
        if prompt.trim().is_empty() {
            return Err(Error::EmptyPrompt);
        }
        // Static profiles can reject unsupported effort without a credential
        // or a network call. Dynamic adapters validate their fresh metadata.
        match provider {
            #[cfg(feature = "openai")]
            Provider::OpenAi => inference_keel_core::validate_reasoning_effort(
                provider,
                inference_keel_openai::reasoning_efforts(model).as_ref(),
                effort,
            )?,
            #[cfg(feature = "gemini")]
            Provider::Gemini => inference_keel_core::validate_reasoning_effort(
                provider,
                inference_keel_gemini::reasoning_efforts(model).as_ref(),
                effort,
            )?,
            _ => {}
        }
        self.stream_inner(provider, model, prompt, Some(effort))
            .await
    }

    async fn stream_inner(
        &self,
        provider: Provider,
        model: &str,
        prompt: &str,
        #[allow(unused_variables)] effort: Option<&ReasoningEffort>,
    ) -> Result<EventStream, Error> {
        self.require(provider, Capability::TextStreaming)?;
        validate_model(model)?;
        if prompt.trim().is_empty() {
            return Err(Error::EmptyPrompt);
        }
        match provider {
            #[cfg(feature = "ollama")]
            Provider::Ollama => {
                if let Some(selected) = effort {
                    inference_keel_ollama::stream_chat_with_effort(
                        &self.ollama,
                        &self.url(Provider::Ollama, "/api/chat"),
                        model,
                        prompt,
                        selected,
                        &self.url(Provider::Ollama, "/api/show"),
                        self.max_output_tokens,
                    )
                    .await
                } else {
                    inference_keel_ollama::stream_chat(
                        &self.ollama,
                        &self.url(Provider::Ollama, "/api/chat"),
                        model,
                        prompt,
                        self.max_output_tokens,
                    )
                    .await
                }
            }
            #[cfg(feature = "openai")]
            Provider::OpenAi => {
                if let Some(selected) = effort {
                    inference_keel_openai::stream_chat_with_effort(
                        self.http(Provider::OpenAi),
                        &self.url(Provider::OpenAi, "/responses"),
                        &self.key(provider)?,
                        model,
                        prompt,
                        selected,
                        self.max_output_tokens,
                    )
                    .await
                } else {
                    inference_keel_openai::stream_chat(
                        self.http(Provider::OpenAi),
                        &self.url(Provider::OpenAi, "/responses"),
                        &self.key(provider)?,
                        model,
                        prompt,
                        self.max_output_tokens,
                    )
                    .await
                }
            }
            #[cfg(feature = "anthropic")]
            Provider::Anthropic => {
                if let Some(selected) = effort {
                    inference_keel_anthropic::stream_chat_with_effort(
                        self.http(Provider::Anthropic),
                        &self.url(Provider::Anthropic, "/messages"),
                        &self.key(provider)?,
                        model,
                        prompt,
                        selected,
                        &self.url(Provider::Anthropic, "/models"),
                        self.max_output_tokens,
                    )
                    .await
                } else {
                    inference_keel_anthropic::stream_chat(
                        self.http(Provider::Anthropic),
                        &self.url(Provider::Anthropic, "/messages"),
                        &self.key(provider)?,
                        model,
                        prompt,
                        self.max_output_tokens,
                    )
                    .await
                }
            }
            #[cfg(feature = "gemini")]
            Provider::Gemini => {
                if let Some(selected) = effort {
                    inference_keel_gemini::stream_chat_with_effort(
                        self.http(Provider::Gemini),
                        &self.url(Provider::Gemini, ""),
                        &self.key(provider)?,
                        model,
                        prompt,
                        selected,
                        self.max_output_tokens,
                    )
                    .await
                } else {
                    inference_keel_gemini::stream_chat(
                        self.http(Provider::Gemini),
                        &self.url(Provider::Gemini, ""),
                        &self.key(provider)?,
                        model,
                        prompt,
                        self.max_output_tokens,
                    )
                    .await
                }
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Unsupported {
                provider,
                capability: Capability::TextStreaming,
            }),
        }
    }
}

fn validate_model(model: &str) -> Result<(), Error> {
    if model.is_empty() || model.contains("::") || model.chars().any(char::is_whitespace) {
        Err(Error::InvalidModel)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_local_tag_but_not_a_provider_override() {
        assert!(validate_model("gpt-local:latest").is_ok());
        for model in ["", " vendor", "vendor::test", "multi word"] {
            assert_eq!(validate_model(model), Err(Error::InvalidModel));
        }
    }

    #[test]
    fn output_limit_is_unset_by_default_and_belongs_to_one_client() {
        let client = Client::new().unwrap();
        let limited = client
            .clone()
            .with_max_output_tokens(NonZeroU32::new(9000).unwrap());
        assert_eq!(client.max_output_tokens(), None);
        assert_eq!(limited.max_output_tokens(), NonZeroU32::new(9000));
    }

    #[test]
    fn capabilities_follow_the_feature_selection() {
        let client = Client::new().unwrap();
        for (provider, enabled) in [
            (Provider::OpenAi, cfg!(feature = "openai")),
            (Provider::Anthropic, cfg!(feature = "anthropic")),
            (Provider::Gemini, cfg!(feature = "gemini")),
            (Provider::Ollama, cfg!(feature = "ollama")),
        ] {
            assert_eq!(
                client.supports(provider, Capability::TextStreaming),
                enabled
            );
            assert_eq!(
                client.supports(provider, Capability::ResponseUsage),
                enabled
            );
            assert_eq!(
                client.supports(provider, Capability::ModelDiscovery),
                enabled
            );
            assert_eq!(
                client.supports(provider, Capability::ReasoningEffortDiscovery),
                enabled
            );
            assert_eq!(
                client.supports(provider, Capability::ReasoningEffort),
                enabled
            );
            let reports = (provider == Provider::OpenAi && cfg!(feature = "account-openai"))
                || (provider == Provider::Anthropic && cfg!(feature = "account-anthropic"));
            assert_eq!(client.supports(provider, Capability::AccountUsage), reports);
            assert_eq!(client.supports(provider, Capability::AccountCost), reports);
            assert_eq!(
                client.supports(provider, Capability::ToolCalls),
                matches!(
                    provider,
                    Provider::OpenAi | Provider::Anthropic | Provider::Gemini | Provider::Ollama
                ) && enabled
            );
            for capability in [Capability::StructuredOutput, Capability::OAuthSignIn] {
                assert!(!client.supports(provider, capability));
                assert_eq!(
                    client.require(provider, capability),
                    Err(Error::Unsupported {
                        provider,
                        capability
                    })
                );
            }
        }
    }

    #[tokio::test]
    async fn tool_capabilities_require_explicit_enabled_provider_and_valid_definitions() {
        let client = Client::new().unwrap();
        let request = ToolRequest {
            model: "fixture",
            prompt: "fixture",
            tools: &[],
        };
        for provider in [
            Provider::OpenAi,
            Provider::Anthropic,
            Provider::Gemini,
            Provider::Ollama,
            Provider::OllamaCloud,
        ] {
            for capability in [Capability::ToolCalls, Capability::ToolResults] {
                let enabled = (provider == Provider::OpenAi && cfg!(feature = "openai"))
                    || (provider == Provider::Anthropic && cfg!(feature = "anthropic"))
                    || (provider == Provider::Gemini && cfg!(feature = "gemini"))
                    || (provider == Provider::Ollama && cfg!(feature = "ollama"));
                assert_eq!(client.supports(provider, capability), enabled);
                let expected = if enabled {
                    Error::InvalidToolDefinition
                } else {
                    Error::Unsupported {
                        provider,
                        capability,
                    }
                };
                let actual = if capability == Capability::ToolCalls {
                    client.stream_with_tools(provider, "", request).await.err()
                } else {
                    client
                        .start_tool_conversation(provider, "", request)
                        .await
                        .err()
                };
                assert_eq!(actual, Some(expected));
            }
        }
    }

    #[tokio::test]
    async fn hosted_ollama_account_capabilities_never_leak_to_local_provider() {
        let client = Client::new().unwrap();
        let cloud = Provider::OllamaCloud;
        let enabled = cfg!(feature = "ollama-cloud");
        for capability in [Capability::RelativeAccountUsage, Capability::CreditBalance] {
            assert_eq!(client.supports(cloud, capability), enabled);
            assert!(!client.supports(Provider::Ollama, capability));
        }
        for capability in [
            Capability::TextStreaming,
            Capability::ModelDiscovery,
            Capability::AccountUsage,
            Capability::AccountCost,
            Capability::ResponseUsage,
            Capability::ReasoningEffort,
        ] {
            assert!(!client.supports(cloud, capability));
        }
        let expected = if enabled {
            Error::MissingCloudCredential(cloud)
        } else {
            Error::Unsupported {
                provider: cloud,
                capability: Capability::RelativeAccountUsage,
            }
        };
        assert_eq!(
            client
                .ollama_cloud_usage("", CloudUsageRange::Hours24, CloudUsageScope::Personal)
                .await,
            Err(expected)
        );
        let expected = if enabled {
            Error::MissingCloudCredential(cloud)
        } else {
            Error::Unsupported {
                provider: cloud,
                capability: Capability::CreditBalance,
            }
        };
        assert_eq!(client.ollama_cloud_balance("").await, Err(expected));
    }

    #[tokio::test]
    async fn account_reports_require_explicit_credential_and_enabled_adapter() {
        let client = Client::new().unwrap();
        let range = ReportRange::new(1788220800, 1788393600).unwrap();
        for provider in [
            Provider::Ollama,
            Provider::Gemini,
            Provider::OpenAi,
            Provider::Anthropic,
        ] {
            if client.supports(provider, Capability::AccountUsage) {
                assert_eq!(
                    client.account_usage(provider, "", range, None).await,
                    Err(Error::MissingAdminCredential(provider))
                );
                assert_eq!(
                    client.account_cost(provider, "", range, None).await,
                    Err(Error::MissingAdminCredential(provider))
                );
            } else {
                assert_eq!(
                    client
                        .account_usage(provider, "synthetic", range, None)
                        .await,
                    Err(Error::Unsupported {
                        provider,
                        capability: Capability::AccountUsage
                    })
                );
                assert_eq!(
                    client
                        .account_cost(provider, "synthetic", range, None)
                        .await,
                    Err(Error::Unsupported {
                        provider,
                        capability: Capability::AccountCost
                    })
                );
            }
        }
    }

    #[tokio::test]
    async fn empty_prompt_or_disabled_adapter_fails_before_network() {
        let client = Client::new().unwrap();
        let result = client.stream_text(Provider::Ollama, "mock", " ").await;
        if cfg!(feature = "ollama") {
            assert!(matches!(result, Err(Error::EmptyPrompt)));
        } else {
            assert!(matches!(
                result,
                Err(Error::Unsupported {
                    provider: Provider::Ollama,
                    capability: Capability::TextStreaming
                })
            ));
        }
    }
}

#[cfg(all(test, feature = "openai", feature = "gemini"))]
mod effort_tests {
    use super::*;
    #[tokio::test]
    async fn exact_model_effort_rejected_before_credentials_or_network() {
        let client = Client::new().unwrap();
        let cases = [
            (
                Provider::OpenAi,
                "gpt-6.3-astra-unknown",
                ReasoningEffort::Named("high".into()),
                Error::Unsupported {
                    provider: Provider::OpenAi,
                    capability: Capability::ReasoningEffort,
                },
            ),
            (
                Provider::OpenAi,
                "gpt-5.4",
                ReasoningEffort::Named("max".into()),
                Error::InvalidReasoningEffort(Provider::OpenAi),
            ),
            (
                Provider::Gemini,
                "gemini-3-pro-preview",
                ReasoningEffort::Named("medium".into()),
                Error::InvalidReasoningEffort(Provider::Gemini),
            ),
        ];
        for (provider, model, effort, expected) in cases {
            assert!(
                matches!(client.stream_with_effort(provider, model, "fixture", &effort).await, Err(e) if e == expected)
            );
        }
    }
}
