---
title: Remaining work
tags:
  - inference-keel
  - reference
---

# Remaining work

As of 2026-12-31. The library is at version 0.1.0, is not published, and has no release. Text
streaming, model listing, reasoning effort and tool calls work for OpenAI, Anthropic, Gemini and
Ollama, with optional account reports. There is no separate plan in this repository, so this note is
the list of what is left.

## P1: correctness and checks

- [ ] **Run the checks in CI.** No workflow builds or tests the code. Done when format, lints, tests
  with all features, each feature alone and no default features run on every pull request. Source:
  [review notes](review/2026-12-27-review-notes.md) section 2, [testing](testing.md).
- [ ] **Let callers set the output limit for Anthropic.** Answers are capped at 1024 tokens, and a
  longer answer ends in `StreamFailed` after its text. Done when the limit is a setting and a cut
  answer is reported as cut, not as a failure. Source:
  [review notes](review/2026-12-27-review-notes.md) section 1,
  [Anthropic adapter](../crates/anthropic/src/lib.rs).

## P2: planned scope

- [ ] **Test against recorded streams.** All fixtures are written by hand and have missed a real
  response shape before. Done when each provider has a few recorded, redacted streams that the tests
  replay. Source: [review notes](review/2026-12-27-review-notes.md) section 3.
- [ ] **Pass credentials through configuration.** The facade reads keys from the environment. Done
  when a caller can pass them in code and the environment is one option. Source:
  [architecture](architecture.md).
- [ ] **Choose a license and a publication plan.** There is no license file, and publishing needs
  approval. Done when both are recorded. Source: [AGENTS.md](../AGENTS.md),
  [Cargo.toml](../Cargo.toml).

## P3: later

- [ ] **Decide on more provider features.** Compatible Chat Completions, token counting, OAuth,
  Ollama embeddings, hosted Ollama inference and structured output are not implemented. Done when
  each is approved or dropped. Source: [providers](providers.md).
- [ ] **Connect the first application.** The planned uses are described, and none is shipped. Done
  when one application calls the library. Source: [architecture](architecture.md).
- [ ] **Record a live check per provider.** Live checks are opt-in and no result is recorded. Done
  when each provider has a dated result. Source: [testing](testing.md).

## In progress

- No pull requests are open. Pending dependency updates are listed in
  [#13](https://github.com/pyrlyn/inference-keel/issues/13).
