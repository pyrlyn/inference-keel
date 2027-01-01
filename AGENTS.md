# InferenceKeel contributor guidance

Before changes, read the current
[Pyrlyn organization policy](https://github.com/pyrlyn/.github/blob/main/docs/Home.md),
including the Markdown filename rule. Apply only
[engineering profiles](https://github.com/pyrlyn/.github/blob/main/docs/profiles/index.md)
relevant to this repository.

Follow more-specific project and nested agent instructions without silently waiving
mandatory organization safety or owner-approval rules. If applicable instructions conflict
or the canonical policy is unavailable for a policy-sensitive change, ask the maintainer.

- Keep the public inference interface provider-neutral. Put provider-specific
  wire types, credentials and tests in the matching provider crate.
- Keep provider crates opt-in; prove minimal builds do not pull unrelated
  adapters or networking. Providers are always selected explicitly.
- Use each provider's official API reference as the contract; update the
  Markdown documentation and source links in the same change as functionality.
  OpenCode is a discovery reference, not code to import.
- Distinguish implemented, unsupported, and unknown capabilities. Do not
  synthesize usage, infer effort from an arbitrary model name, or silently
  redirect requests to another provider.
- Use deterministic protocol fixtures. When credentials, permissions and
  a suitable model are available, supplement with opt-in live end-to-end
  tests; never put real credentials in tests or run metered requests by default.
- Do not publish packages to crates.io until explicitly approved.

## CI workflows

`.github/workflows/ci.yml` and `ci-command.yml` are generated from the CUE package in `ci/cue`,
which takes the shared rules from [pyrlyn/ci](https://github.com/pyrlyn/ci). Edit the CUE, never
the YAML, and keep the commands in `docs/testing.md` the same as in the workflow:

```bash
bash ci/cue/gen.sh         # write the workflows
bash ci/cue/gen.sh check   # fail when they differ
bash ci/cue/gen.sh update  # take the newest pyrlyn/ci, then write them
```
