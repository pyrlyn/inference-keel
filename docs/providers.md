# Provider protocols and source references

We use [OpenCode's provider catalog](https://opencode.ai/docs/providers) for
discovery. The wire implementation follows each provider's documentation;
no TypeScript provider implementation was imported.

| Adapter | Implemented in this slice | Official sources | Separate work, not implemented |
| --- | --- | --- | --- |
| OpenAI | Responses SSE, bearer-authenticated text, final token usage, model listing, [function calls and stateless result continuation](tool-calling.md); optional organization reports | [Streaming Responses](https://developers.openai.com/api/docs/guides/streaming-responses), [Authentication](https://developers.openai.com/api/reference/overview), [Models](https://developers.openai.com/api/reference/resources/models/methods/list) | Separate compatible Chat Completions transport |
| Anthropic | Messages SSE, API key and API version, final token usage, paginated model listing, [function calls and result continuation](tool-calling.md); optional organization reports | [Streaming Messages](https://platform.claude.com/docs/en/build-with-claude/streaming), [API overview](https://platform.claude.com/docs/en/api/overview), [Models](https://platform.claude.com/docs/en/api/models/list) | [Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting), [OAuth](https://platform.claude.com/docs/en/manage-claude/oauth-apps/overview) |
| Gemini | Developer API streamGenerateContent, API key, usage metadata, paginated model listing, declared methods and [function calls and result continuation](tool-calling.md) | [GenerateContent](https://ai.google.dev/api/generate-content), [API keys](https://ai.google.dev/gemini-api/docs/api-key), [Models](https://ai.google.dev/api/models) | [countTokens](https://ai.google.dev/api/tokens), [OAuth](https://ai.google.dev/gemini-api/docs/oauth), [Cloud billing](https://ai.google.dev/gemini-api/docs/billing) |
| Ollama | Native local chat and final token counts over NDJSON; installed models, effort discovery and [function calls and result continuation](tool-calling.md) | [Chat endpoint](https://docs.ollama.com/api/chat), [Streaming](https://docs.ollama.com/api/streaming), [Usage](https://docs.ollama.com/api/usage), [List models](https://docs.ollama.com/api/tags), [Thinking controls](https://docs.ollama.com/capabilities/thinking) | Embeddings; hosted inference is separate |
| Ollama Cloud | Read-only relative account usage and credit balances; separate explicit Bearer API key | [Cloud usage](https://docs.ollama.com/api/cloud-usage), [Balance](https://docs.ollama.com/api/balance) | Hosted inference, per-model grouping, credit purchases |

See [organization reporting](account-reporting.md) and [Ollama Cloud reporting](ollama-cloud.md) for the separate account contracts and credential requirements.

## Output limit

`Client::with_max_output_tokens` sets the most output tokens a model may generate for one answer. It
applies to every request of that client; clone the client to use another limit. A tool conversation
keeps the limit it was started with. The provider decides which values a model accepts.

| Adapter | Field | Without a limit | Reported by the provider as |
| --- | --- | --- | --- |
| OpenAI | [`max_output_tokens`](https://developers.openai.com/api/docs/guides/reasoning), reasoning tokens included | provider default | `response.incomplete` with reason `max_output_tokens` |
| Anthropic | [`max_tokens`](https://platform.claude.com/docs/en/api/http/messages/create) | 1024, because the API requires a value | [stop reason](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) `max_tokens` or `model_context_window_exceeded` |
| Gemini | [`generationConfig.maxOutputTokens`](https://ai.google.dev/api/generate-content) | provider default | finish reason `MAX_TOKENS` |
| Ollama | [`options.num_predict`](https://docs.ollama.com/api/chat) | default of the local model | `done_reason: "length"` |

An answer that reaches the limit ends with `Error::OutputLimitReached`, on every adapter. A full
context window ends it the same way, since OpenAI and Ollama do not tell the two apart. A stream
yields the text it received and the reported usage before the error. It never proposes a tool call
from such an answer, not even a complete one. A completed-turn conversation returns the error and
keeps its previous turn. `StreamFailed` and `RequestFailed` stay for broken, refused and malformed
responses.

## Provider onboarding

Look up inference routes, versions, model IDs, stream completion, authentication,
usage, limits and admin/account endpoints before implementing a new adapter.
Record official URLs for each capability and hold its flag false until
implemented and verified. Keep OAuth sign-in, identity and account billing
separate from inference credentials. Never reuse private session tokens or
assume consumer subscriptions pay third-party API charges.

Compatible APIs still belong to separate providers. Don't route prompts or
authentication to a model's inferred origin, or auto-run model-proposed tools.
