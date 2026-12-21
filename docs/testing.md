# Verification

Once Cargo dependencies are cached, run the network-independent checks:

```sh
cargo test --locked --offline --workspace --all-features --all-targets
cargo test --locked --offline -p inference-keel --no-default-features
cargo test --locked --offline -p inference-keel --features ollama
cargo clippy --locked --offline --workspace --all-features --all-targets -- -D warnings
cargo fmt --all --check
```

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
