# Workspace and consumer boundaries

- `inference-keel-core`: provider IDs, capabilities, normalized events and errors;
  no HTTP implementation.
- `inference-keel-http`: shared bounded SSE framing, report body reading and common effort wire encoding. No model routing,
  credentials or inference policy.
- `inference-keel-openai`, `inference-keel-anthropic`, `inference-keel-gemini`
  and `inference-keel-ollama`: independent Rust adapters. Ollama's native NDJSON
  transport does not depend on the shared SSE parser.
- `inference-keel-ollama-cloud`: explicit opt-in hosted account-only adapter,
  separate from local Ollama; no inference or credit purchasing.
- `inference-keel-test-support`: shared loopback fixtures, a dev-dependency only.
- `inference-keel`: facade that enables adapters via Cargo features, explicitly
  dispatches and exposes the same streaming API for each. Direct adapter
  consumers own endpoint validation and must configure their HTTP client to
  avoid following redirects to a different origin; facade cloud clients
  disable redirects, and local Ollama additionally disables proxies. The
  facade validates the endpoints it is configured with.

Use `Client::supports(provider, capability)` before showing optional
functionality. The method reports the built SDK adapter, not live reachability,
model entitlements, account permissions or a guarantee that every response
includes usage. `require` returns a typed Unsupported error; neither function
probes the network. Missing usage stays distinct from zero. Inference token
counts do not represent financial costs.

## Planned application use

- **Octo:** the Rust caller enables only needed provider features. It may use
  the SDK for model requests; user/application authorization and tool execution
  stay under Octo's controls, not in the SDK.
- **Vylnar:** choose the native host/service interface before wiring Swift to a
  Rust abstraction. The application's entitlements, user consent, key storage
  and action confirmation stay in Vylnar. No integration is shipped yet.

## Keys and endpoints

`Client::new()` sends every provider's requests to its official endpoint and
reads the inference key from the environment at each request:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`. An application that
keeps keys in its own secure storage supplies them in code instead:

```rust
use inference_keel::{Client, Provider, ProviderConfig};

let client = Client::new()?
    .with_provider(Provider::OpenAi, ProviderConfig::new().api_key(key))?
    .with_provider(
        Provider::Anthropic,
        ProviderConfig::new()
            .endpoint("https://gateway.example/v1")
            .api_key_from_environment(),
    )?;
```

- `with_provider` replaces both settings of one provider and leaves the others
  alone. It fails with `Unsupported` when the adapter is not in the build.
- A `ProviderConfig` has no key until it is given one. It does not fall back to
  the environment, so setting only an endpoint never sends the official
  service's key there; `api_key_from_environment()` asks for that explicitly.
  A request that needs a missing key fails with `InvalidConfiguration` before
  any network call.
- `endpoint` is the base URL including the version segment. The SDK appends
  the provider's own paths, so the server must speak that provider's protocol.
- An endpoint must use HTTPS, or HTTP on `localhost`, `127.0.0.1` or `[::1]`;
  loopback HTTP bypasses system proxies. User information, a query or a
  fragment is refused. Local Ollama accepts only a loopback `http://host:port`
  and no key.
- Tool requests keep taking their key as an argument and use the configured
  endpoint. Account reports keep their explicit credentials and always go to
  the official endpoints.

`ProviderConfig` and `Client` print neither the key nor the endpoint in debug
output, and errors carry only the provider. The key stays in process memory
for as long as the client does. Do not place credentials in code, fixtures,
logs, errors or URLs.
