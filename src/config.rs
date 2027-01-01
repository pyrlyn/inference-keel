//! Per-provider keys and endpoints supplied by the embedder.

use inference_keel_core::{Error, Provider};
use std::fmt;

/// Where one provider's requests go and which inference key they carry.
///
/// A new configuration uses the provider's official endpoint and has no key.
/// In particular it does not read the environment by itself, so a key exported
/// for the official service never reaches a configured endpoint by accident.
/// Apply it with [`Client::with_provider`](crate::Client::with_provider).
#[derive(Clone, Default)]
pub struct ProviderConfig {
    endpoint: Option<String>,
    key: Key,
    /// Plain HTTP is loopback only, so it must not go through a system proxy.
    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    direct: Option<reqwest::Client>,
}

#[derive(Clone, Default)]
enum Key {
    #[default]
    Missing,
    Environment,
    #[cfg_attr(
        not(any(feature = "openai", feature = "anthropic", feature = "gemini")),
        allow(dead_code, reason = "only the cloud adapters send a key")
    )]
    Explicit(String),
}

impl ProviderConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// The inference key for text streams and model discovery. Tool requests
    /// and account reports keep taking their key as an argument.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.key = Key::Explicit(key.into());
        self
    }

    /// Reads the provider's usual variable, such as `OPENAI_API_KEY`, at each request.
    pub fn api_key_from_environment(mut self) -> Self {
        self.key = Key::Environment;
        self
    }

    /// The base URL that replaces the official one, including any version
    /// segment: `https://gateway.example/v1`. It must use HTTPS, or HTTP on a
    /// loopback host, and must not contain user information, a query or a
    /// fragment. Local Ollama accepts a loopback `http://host:port` only.
    pub fn endpoint(mut self, base: impl Into<String>) -> Self {
        self.endpoint = Some(base.into());
        self
    }

    pub(crate) fn validated(self, provider: Provider) -> Result<Self, Error> {
        match provider {
            #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
            Provider::OpenAi | Provider::Anthropic | Provider::Gemini => {
                self.validated_cloud(provider)
            }
            #[cfg(feature = "ollama")]
            Provider::Ollama => self.validated_ollama(),
            _ => Err(Error::InvalidConfiguration(provider)),
        }
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    fn validated_cloud(mut self, provider: Provider) -> Result<Self, Error> {
        let error = Error::InvalidConfiguration(provider);
        if let Key::Explicit(key) = &self.key
            && (key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()))
        {
            return Err(error);
        }
        if let Some(endpoint) = &self.endpoint {
            let url = base_url(endpoint).ok_or(error)?;
            match url.scheme() {
                "https" => {}
                "http" if is_loopback(&url) => {
                    self.direct = Some(crate::cloud_client(reqwest::Client::builder().no_proxy())?);
                }
                _ => return Err(error),
            }
            self.endpoint = Some(url.as_str().trim_end_matches('/').to_owned());
        }
        Ok(self)
    }

    #[cfg(feature = "ollama")]
    fn validated_ollama(mut self) -> Result<Self, Error> {
        let error = Error::InvalidConfiguration(Provider::Ollama);
        // The local adapter never sends a key, so accepting one would mislead.
        if !matches!(self.key, Key::Missing) {
            return Err(error);
        }
        if let Some(endpoint) = &self.endpoint {
            let url = base_url(endpoint).ok_or(error)?;
            if url.scheme() != "http" || !is_loopback(&url) || url.path() != "/" {
                return Err(error);
            }
            self.endpoint = Some(url.as_str().trim_end_matches('/').to_owned());
        }
        Ok(self)
    }

    #[cfg(any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "ollama"
    ))]
    pub(crate) fn base(&self) -> Option<&str> {
        self.endpoint.as_deref()
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    pub(crate) fn direct_client(&self) -> Option<&reqwest::Client> {
        self.direct.as_ref()
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    pub(crate) fn key(&self, provider: Provider) -> Result<String, Error> {
        match &self.key {
            Key::Missing => Err(Error::InvalidConfiguration(provider)),
            Key::Environment => environment_key(provider),
            Key::Explicit(key) => Ok(key.clone()),
        }
    }
}

/// Never prints the key, or an endpoint that may still hold credentials.
impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let endpoint = match self.endpoint {
            Some(_) => "custom",
            None => "official",
        };
        let key = match self.key {
            Key::Missing => "missing",
            Key::Environment => "environment",
            Key::Explicit(_) => "explicit",
        };
        f.debug_struct("ProviderConfig")
            .field("endpoint", &format_args!("{endpoint}"))
            .field("api_key", &format_args!("{key}"))
            .finish()
    }
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(crate) fn environment_key(provider: Provider) -> Result<String, Error> {
    let variable = match provider {
        Provider::OpenAi => "OPENAI_API_KEY",
        Provider::Anthropic => "ANTHROPIC_API_KEY",
        Provider::Gemini => "GEMINI_API_KEY",
        _ => return Err(Error::RequestFailed(provider)),
    };
    std::env::var(variable)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or(Error::RequestFailed(provider))
}

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama"
))]
fn base_url(endpoint: &str) -> Option<reqwest::Url> {
    let url = reqwest::Url::parse(endpoint).ok()?;
    (url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none())
    .then_some(url)
}

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama"
))]
fn is_loopback(url: &reqwest::Url) -> bool {
    matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
}

#[cfg(all(
    test,
    any(feature = "openai", feature = "anthropic", feature = "gemini")
))]
mod tests {
    use super::*;
    use crate::Client;

    const ENVIRONMENT_KEY: &str = "synthetic-environment-key";

    /// Runs itself again with the variables set: changing this process's
    /// environment would be unsafe next to other tests.
    #[test]
    fn environment_is_the_default_and_an_option_but_never_a_silent_fallback() {
        const VARIABLES: [&str; 3] = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"];
        if VARIABLES
            .iter()
            .any(|name| std::env::var(name).as_deref() != Ok(ENVIRONMENT_KEY))
        {
            let test = std::thread::current().name().unwrap().to_owned();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test])
                .envs(VARIABLES.map(|name| (name, ENVIRONMENT_KEY)))
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{report}");
            assert!(report.contains("1 passed"), "{report}");
            return;
        }
        for provider in [Provider::OpenAi, Provider::Anthropic, Provider::Gemini] {
            let client = || Client::new().unwrap();
            assert_eq!(client().key(provider).unwrap(), ENVIRONMENT_KEY);
            if !client().supports(provider, crate::Capability::TextStreaming) {
                continue;
            }
            let key = |config| client().with_provider(provider, config)?.key(provider);
            let custom = || ProviderConfig::new().endpoint("https://gateway.example/v1");
            assert_eq!(
                key(custom().api_key_from_environment()).unwrap(),
                ENVIRONMENT_KEY
            );
            assert_eq!(key(custom().api_key("explicit")).unwrap(), "explicit");
            assert_eq!(key(custom()), Err(Error::InvalidConfiguration(provider)));
        }
    }

    #[test]
    fn endpoint_replaces_only_its_own_provider_and_keeps_the_official_default() {
        for (provider, official) in [
            (Provider::OpenAi, "https://api.openai.com/v1/x"),
            (Provider::Anthropic, "https://api.anthropic.com/v1/x"),
            (
                Provider::Gemini,
                "https://generativelanguage.googleapis.com/v1beta/x",
            ),
        ] {
            let client = Client::new().unwrap();
            assert_eq!(client.url(provider, "/x"), official);
            if !client.supports(provider, crate::Capability::TextStreaming) {
                continue;
            }
            for base in ["https://gateway.example/v1", "https://gateway.example/v1/"] {
                let client = Client::new()
                    .unwrap()
                    .with_provider(provider, ProviderConfig::new().endpoint(base))
                    .unwrap();
                assert_eq!(client.url(provider, "/x"), "https://gateway.example/v1/x");
                assert_eq!(client.url(Provider::Ollama, ""), "http://127.0.0.1:11434");
            }
        }
    }
}
