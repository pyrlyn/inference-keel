# InferenceKeel contributor guidance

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
