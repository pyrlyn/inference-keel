# Function-call proposals and continuation

With the `openai`, `anthropic`, `gemini` or `ollama` feature, `Capability::ToolCalls`
reports an implemented provider adapter, not a guarantee that a specific
model or account supports tools. All other adapters return
`Error::Unsupported`. OpenAI, Anthropic, Gemini and local Ollama support `Capability::ToolResults`.

## OpenAI Responses

```rust,no_run
use inference_keel::{Client, FunctionTool, Provider, StreamEvent, ToolRequest};
use futures_util::StreamExt;

async fn proposals(key: &str, model: &str) -> Result<(), inference_keel::Error> {
    let client = Client::new()?;
    let tools = [FunctionTool {
        name: "lookup".into(),
        description: "Look up a public catalog entry".into(),
        parameters_json: r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}"#.into(),
        strict: true,
    }];
    let mut stream = client.stream_with_tools(Provider::OpenAi, key, ToolRequest {
        model,
        prompt: "Find the catalog entry.",
        tools: &tools,
    }).await?;
    while let Some(event) = stream.next().await {
        if let StreamEvent::ToolCall(proposal) = event? {
            // This is untrusted model output. Validate it against the schema,
            // check permissions, and explicitly decide what to do with it.
            // proposal.call_id, proposal.item_id, proposal.name, proposal.arguments_json
            let _ = proposal;
        }
    }
    Ok(())
}
```

The function definitions use JSON Schema text (an object schema is required)
and a caller-selected strict flag. The SDK rejects empty/duplicate/invalid
names, non-object schemas and requests with over 128 function definitions.
It does not implement the provider's complete strict schema subset or
validate generated arguments against the full schema. A generated call is
never an instruction to execute anything automatically.

The adapter sends explicitly supplied credentials to the native Responses
endpoint, with `stream: true` and `store: false`. The former text-only stream
methods are unchanged. The tool response accumulates argument deltas by
output index and item ID, verifies their complete argument text and
function identity against the final item and the completed response.
Incomplete, refused, malformed or failed streams do not release function
proposals. Proposals are buffered until terminal completion; they are
emitted in output order before final usage. Text deltas remain incremental.
The adapter bounds each call's argument length to 1 MiB and at most 128
calls. Arguments must be a JSON object; values are not otherwise interpreted.

## Anthropic Messages

Use the same `FunctionTool`, `ToolRequest`, and `stream_with_tools` API
with `Provider::Anthropic` and an explicit Anthropic API key. Claude receives
native `tools` definitions containing `name`, `description`, `input_schema`
and `strict` via `POST /v1/messages`, using API version `2026-10-21`.
Text-only and explicit effort requests retain their existing API versions
and shapes.

The SDK accumulates `input_json_delta.partial_json` by content-block index,
verifies that each tool was declared and that each call ID is unique, and
checks the final object when its block closes. A tool without arguments may
stream no argument text, or only empty fragments; its call carries `{}`, the
`input` of its `content_block_start`. A proposal is emitted only
after all blocks close and `message_stop` arrives with stop reason `tool_use`.
A closed block followed by a failed, refused, truncated or otherwise
unsuccessful response never releases any tool calls. An answer cut at the
[output limit](providers.md#output-limit) ends with `OutputLimitReached`, also when
the cut falls inside the arguments of a call. A tool-enabled response
can also finish with normal text and no proposals. Anthropic uses a single
`tool_use.id`, which is returned in both `item_id` and `call_id`; do not
invent an OpenAI-style second identifier. Result submission is available through the completed-turn API below. No tool execution or
provider-hosted tools are enabled.

Official sources:
- [Messages streaming and input JSON deltas](https://platform.claude.com/docs/en/build-with-claude/streaming)
- [Define client tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)
- [Strict tool use and safe terminal conditions](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)

Loopback fixtures verify native headers and request JSON, interleaved
fragmentation, Unicode, text and token counters, duplicate/mismatched IDs
or indices, malformed arguments, and absent/unsuccessful terminal events.

## Gemini GenerateContent

The `gemini` feature supports `stream_with_tools(Provider::Gemini, ...)`
using the explicitly supplied API key and native `streamGenerateContent`
SSE protocol. Function declarations use `parametersJsonSchema`; set
`strict: false` because this API does not expose an equivalent strict flag.
Only complete function-call parts with object arguments are supported; no
special argument-delta protocol is requested. Optional omitted arguments
are an empty object. Calls are buffered in response order until a successful
`STOP` and stream EOF; failed, malformed, truncated or ambiguous calls never
become proposals. Normal text remains incremental, internal thoughts are
not exposed, and final reported token counts retain their existing meaning.

A supplied function-call ID is preserved. For a missing ID, both public ID
fields contain a distinct stream-local handle (`gemini-local-N`), not a
provider ID; duplicates/collisions are rejected. These handles must never be
sent to the provider as wire IDs. Limits are 128 calls, 1 MiB per argument
object and 4 MiB aggregate arguments. The streaming proposal API is not a replay mechanism. For completed turns,
`start_tool_conversation` uses native `generateContent` and retains ordered
model parts and opaque thought signatures privately. `submit_tool_results`
returns explicit string results as JSON objects `{"output":"..."}` inside
ordered `functionResponse` parts with the original function name. The actual
wire ID is echoed only when present; omitted IDs receive unique conversation-
local handles keyed by turn and part index, never sent on the wire. Provider
IDs in the reserved local namespace and reused wire IDs are rejected.
Only successful STOP, single model candidate, native text and function calls
are supported; malformed signatures and unsupported part types fail closed.
Explicit retry retains the old conversation on failure; no auto-execution,
credential storage or paid API test.

Official sources:
- [GenerateContent and candidate terminal reasons](https://aistudio.google.com/api-reference/generate-content)
- [Content parts, FunctionCall, FunctionResponse and function declarations](https://aistudio.google.com/api-reference/caching)

## Ollama (local only)

The `ollama` feature supports native `stream_with_tools(Provider::Ollama, ...)`
on the loopback `/api/chat` endpoint. The SDK sends no API key, uses no proxy
or Cloud fallback, and does not download models. Choose an installed local
model with tool support; daemon-level model routing is outside this SDK.
The request uses native `type: "function"` and `function.parameters`.
Set `strict: false` because strict enforcement is not documented.

Complete native `message.tool_calls` objects are collected in arrival order,
with object-valued arguments. A supplied native ID is retained; omitted IDs
receive separate stream-local `ollama-local-N` handles, never wire IDs.
The optional native index is not a globally unique call identifier.
Duplicate/colliding IDs, unknown functions and malformed arguments fail
closed. Calls are released only after `done: true` (if specified,
`done_reason: "stop"`) and clean EOF. Text stays incremental and thinking
is not exposed. Final prompt/evaluation token counts remain optional.
The shared buffer limits calls to 128, individual argument objects to
1 MiB and aggregate arguments to 4 MiB; NDJSON lines are also bounded.

Completed turns use `start_tool_conversation` with native `/api/chat` and
`stream: false`. Only a complete assistant response is retained. The SDK
replays its native content, thinking, and ordered tool-call objects and
appends `role: "tool"`, `tool_name` and string `content` per result. When
a provider ID is supplied, it is echoed as native `tool_call_id` (see
Message and ToolCall in the native source). No synthetic ID is sent.
Missing IDs get unique local turn/position handles; repeated same-name
calls are paired by original array order as in the documented parallel
example. Repeated explicit indexes for a same-name call without IDs are
ambiguous and rejected. Reused provider IDs, malformed results and
unsupported native message data are rejected. The shared conversation
limits context and commits state only on successful completion, allowing
explicit retry. No tool execution, credential storage or Cloud fallback.
The streaming proposals are still not replay tokens. Separate Ollama Cloud
account capabilities are unchanged.

Official sources: [native chat](https://docs.ollama.com/api/chat),
[streamed tool calling](https://docs.ollama.com/capabilities/tool-calling),
[native wire types](https://github.com/ollama/ollama/blob/main/api/types.go).

## Explicit result continuation

The streaming method above is for proposals only and does not retain replay
state. For multi-step function calling, use the separate **completed-turn**
(non-streaming) API. The SDK keeps an opaque, in-memory history and never
runs the functions itself:

```rust,no_run
use inference_keel::{Client, FunctionResult, Provider, ToolRequest};

async fn continue_once(
    client: &Client,
    key: &str,
    request: ToolRequest<'_>,
    results_from_application: impl FnOnce(&inference_keel::ToolTurn) -> Vec<FunctionResult>,
) -> Result<(), inference_keel::Error> {
    let mut conversation = client.start_tool_conversation(Provider::OpenAi, key, request).await?;
    if !conversation.turn().calls.is_empty() {
        // The application validates and authorizes every proposed function and
        // supplies the actual results. The SDK performs no tool execution.
        let results = results_from_application(conversation.turn());
        let next = client.submit_tool_results(&mut conversation, key, &results).await?;
        // Inspect next.calls; explicitly repeat if the model requests more.
        let _ = next;
    }
    Ok(())
}
```

Use `Capability::ToolResults` to test adapter support. Supply the same
authorized inference account key explicitly on every turn; no credential is
stored. `FunctionResult.call_id` must match a pending call's **call ID**, not its
output item ID. Exactly one result per call is required. Missing, duplicate,
unknown or stale results fail before sending HTTP. Results may arrive in
any order; requests preserve the original call order. A failed request
leaves the previous turn intact, so callers can decide whether to retry the
same results (no implicit retry or repeated tool execution, and retries may
still incur inference charges).

Every request uses `store: false` and requests encrypted reasoning content.
The original user input, unchanged tool definitions and complete returned
message, function-call and reasoning items are replayed in their exact
order, followed by result items. This preserves assistant phase and encrypted
reasoning without exposing either the replay object or reasoning internals.
Unknown item types or absent encrypted reasoning data fail explicitly rather
than silently dropping context or switching to server storage.
The serialized request and retained history are bounded at 4 MiB;
the shared HTTP JSON reader caps responses at 8 MiB. The local conversation is
not serializable, is not logged, and can be dropped when finished. It is not
a guarantee about provider retention policy beyond the documented request
setting. Requests go to the official endpoint unless the client was given
[another one](architecture.md#keys-and-endpoints). No provider-hosted execution,
built-in tools, or arbitrary new user turns are implemented here.

### Anthropic completed turns

The same client methods and `FunctionResult` type work with
`Provider::Anthropic` and an explicit Anthropic inference key. The API
uses `POST /v1/messages` and keeps the entire assistant content array in
its original order, then appends exactly one user message containing every
`tool_result` block, with the corresponding `tool_use_id` and string
`content`. Signed thinking and redacted-thinking blocks are retained
unchanged and privately replayed, never displayed or logged. Missing
signatures, missing redacted data or unknown content block types fail
explicitly; malformed tool IDs, arguments or truncated/refused/other
unsuccessful stop reasons never commit local state. No server tools,
asynchronous tool calls or provider-specific error/structured result blocks
are implemented; this API submits completed text results only.
Unlike OpenAI, Messages has no `store:false` request setting, so it is the
provider's normal stateless Messages protocol, not a promise about service
retention. Use the same authorized inference account and model throughout
the conversation.

Official Anthropic sources:
- [Handle tool calls and result order](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)
- [Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)
- [Thinking blocks and opaque signatures](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks)
- [Thinking with tool use](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use)
- [Create a Message reference](https://platform.claude.com/docs/en/api/http/messages/create)

The Anthropic completed-turn fixtures verify the actual native request,
multiple result IDs, signed and redacted content replay, exact large numeric
input values, failure/retry preservation, usage counters, unsupported
content and malformed/truncated responses.

### OpenAI official sources

- [Function calling and streaming](https://developers.openai.com/api/docs/guides/function-calling)
- [Responses streaming event reference](https://developers.openai.com/api/reference/resources/responses/streaming-events)
- [Create Responses: function tool schema](https://developers.openai.com/api/reference/resources/responses/methods/create)
- [Stateless conversation history](https://developers.openai.com/api/docs/guides/conversation-state)
- [Stateless reasoning and function-call continuation](https://developers.openai.com/api/docs/guides/reasoning)

Synthetic loopback HTTP fixtures exercise authorization, native tool JSON,
interleaved calls, fragmented Unicode argument text, correlation, mismatch,
invalid JSON, unknown tools and failed/incomplete responses. No live paid
provider request is made by these tests.

Completed-turn loopback fixtures also verify exact replay of original prompt, function definitions, assistant phase, opaque encrypted reasoning, multiple results in call order, malformed/unsupported output and caller-controlled retry; no live credentials are used.
