# Account-level usage and cost

Account reporting is separate from the usage events emitted by inference
streams. It is opt-in: enable `account-openai` and/or `account-anthropic`
(the `full` feature enables both). Normal inference features alone do not
enable reporting or add its optional timestamp/decimal dependencies.

```rust,no_run
use inference_keel::{Capability, Client, Provider, ReportRange};

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let client = Client::new()?;
let provider = Provider::OpenAi;
let range = ReportRange::new(1788220800, 1788393600)?; // Sep 1–3, 2026 UTC
if client.supports(provider, Capability::AccountUsage) {
    let admin_key = std::env::var("OPENAI_ADMIN_KEY")?;
    let mut cursor = None;
    loop {
        let page = client.account_usage(provider, &admin_key, range, cursor.as_deref()).await?;
        // Consume page.rows here without logging credential or sensitive data.
        cursor = page.next_page;
        if cursor.is_none() { break; }
    }
}
# Ok(()) }
```

Supply the reporting credential explicitly; the client never reads inference
keys as a fallback. For Claude Console this is an Admin API key, or a Claude
Enterprise key with `read:analytics` scope where applicable. OAuth bearer
tokens, cloud-platform IAM, organization selection, grouping/filtering,
credit balances and subscription usage are not implemented here. Use the
least privileged dedicated reporting key available for your account.

Both methods request ungrouped organization-level daily rows; the range is
inclusive start/exclusive end, 1–31 complete UTC day intervals. Anthropic also
requires a starting date on or after 2026-01-01, with a rolling 365-day
lookback enforced by the service. Supply a recent supported date range.
Each call fetches one bounded page; pass `next_page` unchanged to the same
method with the same credential and range. Empty page rows or absent fields
are **not zero**. Empty provider buckets do not imply complete data and are
not expanded into synthetic rows. Broken, repeated, or missing pagination
tokens fail instead of producing apparently complete results; applications
that collect multiple pages should also track seen cursors defensively.
Anthropic reports a freshness timestamp, which is preserved as RFC 3339;
OpenAI freshness is unknown. Neither result is a final invoice.

`account_cost` returns reported amounts, not estimates from token prices.
Each decimal is kept as text without binary-floating-point rounding.
`CurrencyUnit::Major` means currency major units (OpenAI); `Minor` means
minor units (Claude reports fractional USD cents). Preserve currency and unit
when displaying or adding amounts; no cross-currency conversion is performed.

| Provider | Scope and sources |
| --- | --- |
| OpenAI | [Organization completions usage](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/completions) and [organization costs](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/costs), Bearer Admin API key. Usage covers completions, not all products. |
| Anthropic | [Usage and Cost Analytics API](https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api), `GET /v1/organizations/analytics/usage` and `/cost`, beta header `analytics-usage-cost-2026-08-24` and version `2026-10-21`; [Admin credentials](https://platform.claude.com/docs/en/manage-claude/admin-api-keys). Usage scope can include Claude products beyond API calls, so it is not directly comparable to OpenAI completions. |
| Gemini | Unsupported in the native Developer API adapter. [Google Cloud Monitoring](https://docs.cloud.google.com/monitoring/api/ref_v3/rest/v3/projects.timeSeries/list) has different project/metric/authorization contracts; it is not silently queried with a Gemini API key. |
| Ollama | Unsupported in the local adapter. [Ollama Cloud usage](https://docs.ollama.com/api/cloud-usage) and [balance](https://docs.ollama.com/api/balance) are separate authenticated hosted endpoints with relative ranges and partial current buckets; use the opt-in [Ollama Cloud adapter](ollama-cloud.md). Local requests do not access them. |

Tests use synthetic loopback HTTP servers and verify request paths, headers,
query encoding, paginated usage, decimal costs, error and missing-value
semantics. No live account credentials or metered calls are needed.
