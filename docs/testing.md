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

Provider tests use synthetic wire fixtures. Loopback HTTP tests additionally
exercise real request framing and streaming through the client, without a live
model, credentials or billing. Tests distinguish terminal events from transport
EOF, missing token counts from reported zero, and unsupported features from
requests that failed after dispatch.

For live end-to-end verification, explicitly run the README example with a
configured provider and a synthetic prompt. Ollama can run on an already
running local instance, without internet inference. For cloud providers obtain
permission for potentially billed calls first. Record provider, model, output
or failure, and whether usage was reported. Do not count local fixtures as
live tests.
