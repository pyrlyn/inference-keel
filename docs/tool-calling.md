# Function-call proposals (OpenAI Responses)

With the `openai` feature, `supports(Provider::OpenAi, Capability::ToolCalls)`
reports an implemented adapter, not a guarantee that a specific model or
account supports tools. Other providers return `Error::Unsupported`.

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

The `call_id` is the correlation ID for a subsequent function result;
`item_id` identifies the streamed item. Submitting results or continuing
multi-turn tool execution is deliberately **not yet implemented**: with
`store: false`, a proper continuation also needs the complete replayable
response items, including model reasoning data where applicable. No
provider-hosted execution, shell access, automatic tool execution, arbitrary
tool endpoints or built-in tools are exposed.

Official sources:
- [Function calling and streaming](https://developers.openai.com/api/docs/guides/function-calling)
- [Responses streaming event reference](https://developers.openai.com/api/reference/resources/responses/streaming-events)
- [Create Responses: function tool schema](https://developers.openai.com/api/reference/resources/responses/methods/create)
- [Stateless reasoning and function-call continuation](https://developers.openai.com/api/docs/guides/reasoning)

Synthetic loopback HTTP fixtures exercise authorization, native tool JSON,
interleaved calls, fragmented Unicode argument text, correlation, mismatch,
invalid JSON, unknown tools and failed/incomplete responses. No live paid
provider request is made by these tests.
