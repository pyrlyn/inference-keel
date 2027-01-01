> [!WARNING]
> **In development.** This project has no stable release yet.

<h1><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg"><img src="assets/logo.svg" width="32" height="32" align="absmiddle" alt=""></picture> InferenceKeel</h1>

A Rust SDK for direct access to cloud and local models. Start with one adapter:
no adapters or HTTP stack are linked by default.

```toml
inference-keel = { path = "/path/to/inference-keel", default-features = false, features = ["ollama"] }
```

From a checkout with Ollama running locally and a model already installed:

```sh
cargo run --features ollama --example discover -- ollama
cargo run --features ollama --example discover -- ollama YOUR_INSTALLED_MODEL
cargo run --features ollama --example stream -- ollama YOUR_INSTALLED_MODEL "Hello"
```

| Feature | Protocol or capability | Credentials |
| --- | --- | --- |
| `ollama` | Native local chat, function calls and result continuation | None; loopback only in the facade |
| `openai` | OpenAI Responses, function calls and stateless result continuation | `OPENAI_API_KEY` for text; explicit key for tool requests |
| `anthropic` | Claude Messages, function calls and stateless result continuation | `ANTHROPIC_API_KEY` for text; explicit key for tools |
| `gemini` | Gemini Developer API, function calls and native result continuation | `GEMINI_API_KEY` for text; explicit key for tools |
| `account-openai` | OpenAI organization usage/cost | Explicit admin key |
| `account-anthropic` | Claude organization usage/cost | Explicit reporting key |
| `ollama-cloud` | Ollama Cloud usage and credit balance (read-only) | Explicit cloud API key |
| `full` | All adapters and account features above | Only the chosen adapter's credentials |

The environment variables are the default. `Client::with_provider` takes a key and an endpoint in code instead; see [Keys and endpoints](docs/architecture.md#keys-and-endpoints).

`list_models(provider)` lists the models exposed to your account or local installation; it does not invent missing capabilities. `reasoning_efforts(provider, model)` uses native metadata where available and verified per-model documentation otherwise. Use `stream_with_effort(provider, model, prompt, &effort)` to apply an advertised value; unknown or unsupported values fail explicitly.

Use `Client::with_max_output_tokens` to set the output limit; without it Anthropic requests ask for at most 1024 tokens. A cut answer ends with `Error::OutputLimitReached`, see [Output limit](docs/providers.md#output-limit).

The SDK uses native Rust implementations and does not route to a third-party
proxy or infer the provider from the model name. Cloud examples transmit the
prompt to your selected provider and may incur charges. No cloud request is
made when building or testing. The crate is not published.

- [Architecture and integration](docs/architecture.md)
- [Provider API sources and capability matrix](docs/providers.md)
- [Testing and opt-in live checks](docs/testing.md)
- [Model reasoning effort controls](docs/reasoning.md)
- [Account usage and cost reporting](docs/account-reporting.md)
- [Ollama Cloud account usage and balances](docs/ollama-cloud.md)
- [Function calls and stateless result continuation](docs/tool-calling.md)
- [Remaining work](docs/remaining-work.md)
