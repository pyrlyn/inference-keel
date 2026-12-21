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

Discovery is implemented. Passing effort in requests is not yet implemented.
