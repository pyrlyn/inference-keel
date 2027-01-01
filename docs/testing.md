# Verification

[mise.toml](../mise.toml) pins the Rust version of these checks. No test uses the network or
credentials; once the Cargo dependencies are cached, `--offline` can be added to every command.

```sh
cargo fmt --all --check

# Every crate with all features, then the facade without any
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
cargo clippy --locked -p inference-keel --no-default-features --all-targets -- -D warnings
cargo test --locked --workspace --all-features --all-targets
cargo test --locked -p inference-keel --no-default-features --all-targets

# The facade with one feature at a time
for feature in ollama ollama-cloud openai anthropic gemini account-openai account-anthropic; do
  cargo clippy --locked -p inference-keel --no-default-features --features "$feature" --all-targets -- -D warnings
  cargo test --locked -p inference-keel --no-default-features --features "$feature" --all-targets
done
```

[The `ci` workflow](../.github/workflows/ci.yml) runs the same commands on Linux: once when a pull
request is opened or marked ready for review, on every push to `main`, and when someone with write
access comments `/ci` or `run ci` on the pull request. Drafts and later pushes start nothing. A new
feature of the facade goes into the loop above and into `_features` in
[ci.cue](../ci/cue/ci.cue).

Most provider tests use synthetic wire fixtures. Loopback HTTP tests additionally
exercise real request framing and streaming through the client, without a live
model, credentials or billing. Tests distinguish terminal events from transport
EOF, missing token counts from reported zero, and unsupported features from
requests that failed after dispatch.

## Replayed streams

`tests/replay.rs` sends each file in `tests/streams/` through the public API on
loopback, as a text request and as a tool request. The files keep the field
names, the event order and the chunking of a provider stream, including fields
the adapters ignore.

None of these files was recorded from our own accounts. They come from what the
providers publish:

| Files | Source |
| --- | --- |
| `anthropic-text.sse`, `anthropic-thinking-text.sse`, `anthropic-tool-call.sse` | Responses printed in [Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming) |
| `gemini-text.sse`, `gemini-tool-call.sse` | Developer API responses in Google's [SDK test data](https://github.com/FirebaseExtended/vertexai-sdk-test-data/tree/main/mock-responses/googleai) |
| `ollama-text.ndjson`, `ollama-tool-call.ndjson` | Objects printed in the [chat reference](https://github.com/ollama/ollama/blob/main/docs/api.md); the text deltas between the first and the last are filled in |
| `openai-text.sse` | The streaming example of the [OpenAPI description](https://github.com/openai/openai-openapi/blob/manual_spec/openapi.yaml); the elided text deltas are filled in |
| `openai-tool-call.sse` | Assembled from the event reference in the same description, because it prints no complete stream with a call |

To add or replace a file with a recording:

1. Get permission for the billed call, and use a synthetic prompt and tool.
2. Save the response body only, for example with `curl --no-buffer --output`.
   Response headers name the organization and the request, so never use
   `--include` or `--verbose`.
3. Replace every identifier with one that contains `fixture` and keep its
   prefix, such as `msg_fixture`. Do the same with opaque values such as
   signatures and encrypted reasoning. Empty the user, organization and project
   fields.
4. Replace thinking text and answers that repeat anything private. Leave the
   field order, the event order and the number of chunks as they are.
5. Add the file to `REPLAYS` in `tests/replay.rs` and its origin to the table.

Two tests check this: one fails when an identifying field does not contain
`fixture` or a text looks like a key, the other when a file is not replayed.
They catch slips, not every secret, so read the file before you commit it.

## Live verification

For live end-to-end verification, explicitly run the README example with a
configured provider and a synthetic prompt. Ollama can run on an already
running local instance, without internet inference. For cloud providers obtain
permission for potentially billed calls first. Record provider, model, output
or failure, and whether usage was reported. Do not count local fixtures as
live tests.
