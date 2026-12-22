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
  disable redirects, and local Ollama additionally disables proxies.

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

The facade currently reads inference keys from the caller's environment;
account-reporting credentials are explicit arguments. Embedders
should inject credentials via application-owned secure storage once the facade
exposes a dedicated configuration interface. Do not place credentials in code,
fixtures, logs, errors or URLs.
