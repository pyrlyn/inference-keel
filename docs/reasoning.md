# Reasoning effort

`Client::reasoning_efforts(provider, model)` returns exact accepted values and
the documented or advertised default when known. `ReasoningEffort::Named`
preserves a level name; `ReasoningEffort::Toggle` preserves a boolean control.

| Adapter | Source | Scope |
| --- | --- | --- |
| Ollama | [POST /api/show thinking metadata](https://docs.ollama.com/capabilities/thinking) | Uses a model's `thinking.values` and declared default |
| Anthropic | [GET /v1/models/{model_id}](https://platform.claude.com/docs/en/api/models/retrieve), [versioning](https://platform.claude.com/docs/en/api/versioning) | Uses published model capabilities; this API does not supply a default |
| OpenAI | [Reasoning guide](https://developers.openai.com/api/docs/guides/reasoning) and exact model links in source | Verified Responses model IDs only; GPT-6.3 Astra supports low, medium, high, xhigh and max (default medium) |
| Gemini | [Thinking](https://ai.google.dev/gemini-api/docs/thinking), [GenerateContent ThinkingConfig](https://ai.google.dev/api/generate-content#ThinkingConfig) | Exact documented GenerateContent model IDs only; numeric thinking budgets are a different control |

`None` is an unknown or unreported profile; an empty list is an explicit
report of no supported values. A disabled adapter returns `Unsupported`.
Model listings do not imply effort support. Do not infer from a marketing
name or turn list positions into provider-independent token budgets. For
the same exact model revision through multiple adapters, intersect verified
controls before offering a portable choice. Never silently downgrade or ignore
a requested setting.

Use `Client::stream_with_effort(provider, model, prompt, &effort)` to set
one of the exact values. The old `stream` and `stream_text` methods omit
the setting, preserving the provider default. Unknown or explicitly unsupported
profiles return `Error::Unsupported` with `Capability::ReasoningEffort`; a
known profile with an invalid value returns `Error::InvalidReasoningEffort`.
Anthropic and Ollama query fresh model metadata before inference.

| Adapter | Native request field |
| --- | --- |
| OpenAI | [Responses reasoning.effort](https://developers.openai.com/api/reference/resources/responses/methods/create) |
| Anthropic | [Messages output_config.effort](https://platform.claude.com/docs/en/build-with-claude/effort), using the documented 2026-10-21 version for explicit effort requests |
| Gemini | [generationConfig.thinkingConfig.thinkingLevel](https://ai.google.dev/api/generate-content#ThinkingConfig), uppercase wire enum |
| Ollama | [Chat think](https://docs.ollama.com/api/chat), exact string or boolean |

Anthropic effort controls the whole response, independent of the thinking
mode; no adaptive-thinking mode is implicitly enabled. No token budget is
inferred or changed by this setting.

Offline loopback tests exercise the real adapter request and streaming path on
all four providers, including a fresh discovery request for Anthropic and
Ollama and rejecting an unsupported setting before generation. These are
synthetic transport tests, not live model inference.
