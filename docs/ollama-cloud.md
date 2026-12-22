# Ollama Cloud account reports

Enable the separate `ollama-cloud` feature to use the read-only hosted
account API. The native `ollama` adapter still contacts only the local daemon,
does not use a key, and never falls back to cloud. `full` enables both.
`Provider::OllamaCloud` exposes `Capability::RelativeAccountUsage` and
`Capability::CreditBalance`; inference, models, fixed date-range
organization reporting and streaming are unsupported on this provider.

```rust,no_run
use inference_keel::{Capability, Client, CloudUsageRange, CloudUsageScope, Provider};

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let client = Client::new()?;
if client.supports(Provider::OllamaCloud, Capability::RelativeAccountUsage) {
    // Explicit caller-supplied key; SDK never reads a local or inference secret.
    let key = std::env::var("OLLAMA_API_KEY")?;
    let report = client.ollama_cloud_usage(&key, CloudUsageRange::Days7, CloudUsageScope::Personal).await?;
    let balance = client.ollama_cloud_balance(&key).await?;
    // Use report and balance without logging the key.
    let _ = (report, balance);
}
# Ok(()) }
```

The [Cloud usage API](https://docs.ollama.com/api/cloud-usage) uses GET
`https://ollama.com/api/usage` with Bearer auth. Relative ranges are exactly
24 completed UTC hours, 7 completed UTC days or 30 completed UTC days,
followed by the current partial hour/day. The provider reports its actual
timestamps, inclusive start/exclusive end, granularity, totals and bucket
boundaries. Team scope is explicit and requires a team admin credential.
Missing bucket rows are never fabricated. `partial` describes a time interval
in progress, not whether the provider has fully recorded usage. Usage can
arrive late. Reported usage USD is the value of requests, including usage
covered by the plan and usage paid with purchased credits; it is not necessarily
an out-of-pocket charge. Legacy plans may expose request counts only: the SDK keeps
absent token/currency metrics as `None`, distinct from explicit zero.
This interface is ungrouped: per-model breakdowns are not implemented.

The [Balance API](https://docs.ollama.com/api/balance) uses GET
`https://ollama.com/api/balance`, without query parameters. It reports
remaining included and purchased credits, or legacy session/weekly limit
percentages and reset timestamps. Team members share balances. Dollar
amounts and percentages are exact decimal strings, not binary floats;
the SDK marks USD amounts as currency major units. The two included-plan
formats are kept distinct and missing required balance fields fail.

These calls never purchase credits, alter billing or run generation. The
SDK does not poll automatically; respect the provider's 10 requests per
minute per user limit and recommended one-minute polling interval. HTTP
failures do not expose provider response bodies or secrets.

Tests exercise actual request paths, Bearer headers, range and scope query
encoding, partial intervals, exact numeric precision, legacy/credit plans
and missing metrics against synthetic loopback servers.
