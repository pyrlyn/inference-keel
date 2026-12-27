# Review notes (Dec 27)

Scope: the whole workspace at `dfc4686` (core, http framing, Anthropic, OpenAI, Gemini, Ollama, Ollama Cloud, test support). The bug found in this pass (Anthropic tool calls without arguments) is fixed in a separate pull request.

## 1. Long Anthropic text answers always end in `StreamFailed`

`crates/anthropic/src/lib.rs:19` fixes `max_tokens` at 1024 and the text-only decoder (`crates/anthropic/src/lib.rs:379-384`) fails the stream unless the stop reason is `end_turn` or `stop_sequence`. Any answer that needs more than 1024 output tokens streams all its text and then ends with `StreamFailed`, so the caller cannot tell a truncated but valid answer from a broken connection, and there is no way to raise the limit.

Suggestion: let the caller set `max_tokens`, and report truncation as its own event or error (for example a `Truncated` stop) instead of `StreamFailed`. Document the current behaviour in `docs/providers.md` until then.

## 2. No CI

The repository has no workflow files, so the loopback fixture tests and the minimal-build checks that `AGENTS.md` asks for run only when someone remembers to run them. Suggestion: add the shared CI (fmt, clippy, `cargo test` per feature and `--all-features`, plus a `--no-default-features` build).

## 3. Tests only cover synthetic fixtures

All provider tests use hand-written loopback fixtures. That is the right default, but the empty-arguments case above shows that fixtures written from the docs can miss real wire shapes. Suggestion: record a few real (credential-free, redacted) streams per provider as fixture files and replay them in tests.
