# Provider protocols and source references

We use [OpenCode's provider catalog](https://opencode.ai/docs/providers) for
discovery. The wire implementation follows each provider's documentation;
no TypeScript provider implementation was imported.

| Adapter | Implemented in this slice | Official sources | Separate work, not implemented |
| --- | --- | --- | --- |
| OpenAI | Responses SSE, bearer-authenticated text, final token usage, model listing | [Streaming Responses](https://developers.openai.com/api/docs/guides/streaming-responses), [Authentication](https://developers.openai.com/api/reference/overview), [Models](https://developers.openai.com/api/reference/resources/models/methods/list) | [Organization usage](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage), separate compatible Chat Completions transport |
| Anthropic | Messages SSE, API key and API version, final token usage, paginated model listing | [Streaming Messages](https://platform.claude.com/docs/en/build-with-claude/streaming), [API overview](https://platform.claude.com/docs/en/api/overview), [Models](https://platform.claude.com/docs/en/api/models/list) | [Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting), [Admin credentials](https://platform.claude.com/docs/en/manage-claude/admin-api-keys), [OAuth](https://platform.claude.com/docs/en/manage-claude/oauth-apps/overview) |
| Gemini | Developer API streamGenerateContent, API key, usage metadata, paginated model listing and declared methods | [GenerateContent](https://ai.google.dev/api/generate-content), [API keys](https://ai.google.dev/gemini-api/docs/api-key), [Models](https://ai.google.dev/api/models) | [countTokens](https://ai.google.dev/api/tokens), [OAuth](https://ai.google.dev/gemini-api/docs/oauth), [Cloud billing](https://ai.google.dev/gemini-api/docs/billing) |
| Ollama | Native local chat and final token counts over NDJSON; installed models and effort discovery | [Chat endpoint](https://docs.ollama.com/api/chat), [Streaming](https://docs.ollama.com/api/streaming), [Usage](https://docs.ollama.com/api/usage), [List models](https://docs.ollama.com/api/tags), [Thinking controls](https://docs.ollama.com/capabilities/thinking) | Embeddings, hosted Ollama and its authentication |

## Provider onboarding

Look up inference routes, versions, model IDs, stream completion, authentication,
usage, limits and admin/account endpoints before implementing a new adapter.
Record official URLs for each capability and hold its flag false until
implemented and verified. Keep OAuth sign-in, identity and account billing
separate from inference credentials. Never reuse private session tokens or
assume consumer subscriptions pay third-party API charges.

Compatible APIs still belong to separate providers. Don't route prompts or
authentication to a model's inferred origin, or auto-run model-proposed tools.
