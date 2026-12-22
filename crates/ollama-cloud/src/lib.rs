#![forbid(unsafe_code)]
//! Read-only hosted Ollama account API. No local daemon or inference endpoints.
use chrono::{DateTime, FixedOffset};
use inference_keel_core::{
    CloudCreditBalance, CloudPeriod, CloudUsageBucket, CloudUsageGranularity, CloudUsageMetrics,
    CloudUsageRange, CloudUsageReport, CloudUsageScope, CurrencyUnit, Error, IncludedCloudBalance,
    LegacyLimit, Provider, ReportedAmount,
};
use serde::Deserialize;
use serde_json::Number;

const PROVIDER: Provider = Provider::OllamaCloud;
const FAILURE: Error = Error::RequestFailed(PROVIDER);
const CLOUD: &str = "https://ollama.com";

fn range_wire(range: CloudUsageRange) -> (&'static str, &'static str, i64, i64) {
    match range {
        CloudUsageRange::Hours24 => ("24h", "hour", 3600, 24),
        CloudUsageRange::Days7 => ("7d", "day", 86_400, 7),
        CloudUsageRange::Days30 => ("30d", "day", 86_400, 30),
    }
}
fn scope_wire(scope: CloudUsageScope) -> &'static str {
    match scope {
        CloudUsageScope::Personal => "self",
        CloudUsageScope::Team => "team",
    }
}
fn usd(number: Number) -> ReportedAmount {
    ReportedAmount {
        decimal: number.to_string(),
        currency: "USD".into(),
        unit: CurrencyUnit::Major,
    }
}
fn timestamp(value: &str) -> Result<DateTime<FixedOffset>, Error> {
    let time = DateTime::parse_from_rfc3339(value).map_err(|_| FAILURE)?;
    if time.offset().local_minus_utc() != 0 {
        return Err(FAILURE);
    }
    Ok(time)
}

#[derive(Deserialize)]
struct Period {
    from: String,
    until: String,
}
impl Period {
    fn bounds(&self) -> Result<(DateTime<FixedOffset>, DateTime<FixedOffset>), Error> {
        let from = timestamp(&self.from)?;
        let until = timestamp(&self.until)?;
        if from > until {
            return Err(FAILURE);
        }
        Ok((from, until))
    }
    fn into_public(self) -> CloudPeriod {
        CloudPeriod {
            from: self.from,
            until: self.until,
        }
    }
}
#[derive(Deserialize)]
struct Metrics {
    request_count: u64,
    usage_usd: Option<Number>,
    input_tokens: Option<u64>,
    cached_input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}
impl From<Metrics> for CloudUsageMetrics {
    fn from(value: Metrics) -> Self {
        Self {
            requests: value.request_count,
            usage: value.usage_usd.map(usd),
            input_tokens: value.input_tokens,
            cached_input_tokens: value.cached_input_tokens,
            output_tokens: value.output_tokens,
        }
    }
}
#[derive(Deserialize)]
struct Bucket {
    #[serde(flatten)]
    period: Period,
    #[serde(default)]
    partial: bool,
    #[serde(flatten)]
    metrics: Metrics,
}
#[derive(Deserialize)]
struct Usage {
    range: String,
    scope: String,
    granularity: String,
    #[serde(flatten)]
    period: Period,
    totals: Metrics,
    buckets: Vec<Bucket>,
}
impl Usage {
    fn into_public(
        self,
        range: CloudUsageRange,
        scope: CloudUsageScope,
    ) -> Result<CloudUsageReport, Error> {
        let (wire_range, granularity, seconds, complete_count) = range_wire(range);
        if self.range != wire_range
            || self.scope != scope_wire(scope)
            || self.granularity != granularity
        {
            return Err(FAILURE);
        }
        let (from, until) = self.period.bounds()?;
        let current_start = until.timestamp().div_euclid(seconds) * seconds;
        if from.timestamp_subsec_nanos() != 0
            || from.timestamp() != current_start - complete_count * seconds
        {
            return Err(FAILURE);
        }
        if self.buckets.len() > complete_count as usize + 1 {
            return Err(FAILURE);
        }
        let mut previous = from;
        let mut saw_partial = false;
        let mut buckets = Vec::with_capacity(self.buckets.len());
        for bucket in self.buckets {
            let (start, end) = bucket.period.bounds()?;
            if start < previous
                || end > until
                || start.timestamp_subsec_nanos() != 0
                || start.timestamp().rem_euclid(seconds) != 0
            {
                return Err(FAILURE);
            }
            if bucket.partial {
                if saw_partial || start.timestamp() != current_start || end != until {
                    return Err(FAILURE);
                }
                saw_partial = true;
            } else if start.timestamp() >= current_start
                || end.timestamp_subsec_nanos() != 0
                || end.timestamp() - start.timestamp() != seconds
            {
                return Err(FAILURE);
            }
            previous = end;
            buckets.push(CloudUsageBucket {
                period: bucket.period.into_public(),
                partial: bucket.partial,
                metrics: bucket.metrics.into(),
            });
        }
        Ok(CloudUsageReport {
            range,
            scope,
            granularity: if seconds == 3600 {
                CloudUsageGranularity::Hour
            } else {
                CloudUsageGranularity::Day
            },
            period: self.period.into_public(),
            totals: self.totals.into(),
            buckets,
        })
    }
}

#[derive(Deserialize)]
struct Balance {
    included: Included,
    purchased: Purchased,
}
#[derive(Deserialize)]
struct Purchased {
    balance_usd: Number,
}
#[derive(Deserialize)]
struct Included {
    balance_usd: Option<Number>,
    allowance_usd: Option<Number>,
    period: Option<Period>,
    session: Option<Limit>,
    weekly: Option<Limit>,
}
#[derive(Deserialize)]
struct Limit {
    remaining_percent: Number,
    resets_at: String,
}

// Exact range validation: never round 100.0000000000000001 down to 100.
fn valid_percent(number: &Number) -> bool {
    let repr = number.to_string();
    let (negative, magnitude) = repr
        .strip_prefix('-')
        .map_or((false, repr.as_str()), |s| (true, s));
    let (mantissa, exponent) = magnitude
        .split_once(['e', 'E'])
        .map_or((magnitude, 0), |(m, e)| {
            (
                m,
                e.parse::<i64>().unwrap_or(if e.starts_with('-') {
                    i64::MIN
                } else {
                    i64::MAX
                }),
            )
        });
    let whole_len = mantissa.find('.').unwrap_or(mantissa.len()) as i64;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let significant = digits.trim_start_matches('0');
    if significant.is_empty() {
        return true;
    }
    if negative {
        return false;
    }
    let places = whole_len
        .saturating_sub((digits.len() - significant.len()) as i64)
        .saturating_add(exponent);
    places < 3
        || (places == 3
            && significant.starts_with('1')
            && significant[1..].bytes().all(|b| b == b'0'))
}
impl Limit {
    fn into_public(self) -> Result<LegacyLimit, Error> {
        timestamp(&self.resets_at)?;
        if !valid_percent(&self.remaining_percent) {
            return Err(FAILURE);
        }
        Ok(LegacyLimit {
            remaining_percent: self.remaining_percent.to_string(),
            resets_at: self.resets_at,
        })
    }
}
impl Balance {
    fn into_public(self) -> Result<CloudCreditBalance, Error> {
        let i = self.included;
        let included = match (
            i.balance_usd,
            i.allowance_usd,
            i.period,
            i.session,
            i.weekly,
        ) {
            (Some(balance), Some(allowance), Some(period), None, None) => {
                let (from, until) = period.bounds()?;
                if from == until {
                    return Err(FAILURE);
                }
                IncludedCloudBalance::Credits {
                    balance: usd(balance),
                    allowance: usd(allowance),
                    period: period.into_public(),
                }
            }
            (None, None, None, Some(session), Some(weekly)) => IncludedCloudBalance::Legacy {
                session: session.into_public()?,
                weekly: weekly.into_public()?,
            },
            _ => return Err(FAILURE),
        };
        Ok(CloudCreditBalance {
            included,
            purchased: usd(self.purchased.balance_usd),
        })
    }
}

async fn read<T: serde::de::DeserializeOwned>(
    http: &reqwest::Client,
    base: &str,
    path: &str,
    key: &str,
    queries: &[(&str, &str)],
) -> Result<T, Error> {
    if key.trim().is_empty() {
        return Err(Error::MissingCloudCredential(PROVIDER));
    }
    let mut url = reqwest::Url::parse(base).map_err(|_| FAILURE)?;
    let loopback = url.scheme() == "http"
        && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    if (!loopback && (url.scheme() != "https" || url.host_str() != Some("ollama.com")))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/"
    {
        return Err(FAILURE);
    }
    url.set_path(path);
    if !queries.is_empty() {
        url.query_pairs_mut().extend_pairs(queries);
    }
    let body = inference_keel_http::report_bytes(http.get(url).bearer_auth(key), PROVIDER).await?;
    serde_json::from_slice(&body).map_err(|_| FAILURE)
}
/// Direct authenticated hosted usage; ungrouped, explicit self or team.
pub async fn usage(
    http: &reqwest::Client,
    api_key: &str,
    range: CloudUsageRange,
    scope: CloudUsageScope,
) -> Result<CloudUsageReport, Error> {
    usage_at(http, CLOUD, api_key, range, scope).await
}
async fn usage_at(
    http: &reqwest::Client,
    base: &str,
    key: &str,
    range: CloudUsageRange,
    scope: CloudUsageScope,
) -> Result<CloudUsageReport, Error> {
    let wire = read::<Usage>(
        http,
        base,
        "/api/usage",
        key,
        &[("range", range_wire(range).0), ("scope", scope_wire(scope))],
    )
    .await?;
    wire.into_public(range, scope)
}
/// Read current credit balance; never purchase credits or change billing.
pub async fn balance(http: &reqwest::Client, api_key: &str) -> Result<CloudCreditBalance, Error> {
    balance_at(http, CLOUD, api_key).await
}
async fn balance_at(
    http: &reqwest::Client,
    base: &str,
    key: &str,
) -> Result<CloudCreditBalance, Error> {
    let wire = read::<Balance>(http, base, "/api/balance", key, &[]).await?;
    wire.into_public()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_keel_test_support::{Exchange, run};

    const HOURLY: &str = r#"{"range":"24h","scope":"self","granularity":"hour","from":"2026-09-30T02:00:00Z","until":"2026-10-01T02:30:00Z","totals":{"request_count":8,"usage_usd":0.012345678901234567890123},"buckets":[{"from":"2026-09-30T12:00:00Z","until":"2026-09-30T13:00:00Z","request_count":0,"input_tokens":0,"usage_usd":0},{"from":"2026-10-01T02:00:00Z","until":"2026-10-01T02:30:00Z","partial":true,"request_count":3}]}"#;
    const WEEK: &str = r#"{"range":"7d","scope":"team","granularity":"day","from":"2026-09-24T00:00:00Z","until":"2026-10-01T02:30:00Z","totals":{"request_count":2},"buckets":[{"from":"2026-10-01T00:00:00Z","until":"2026-10-01T02:30:00Z","partial":true,"request_count":2}]}"#;
    const MONTH: &str = r#"{"range":"30d","scope":"self","granularity":"day","from":"2026-09-01T00:00:00Z","until":"2026-10-01T00:00:00Z","totals":{"request_count":0},"buckets":[]}"#;
    const CREDIT: &str = r#"{"included":{"balance_usd":72.500000000000000000001,"allowance_usd":100,"period":{"from":"2026-09-15T09:30:00Z","until":"2026-10-15T09:30:00Z"}},"purchased":{"balance_usd":0}}"#;
    const LEGACY: &str = r#"{"included":{"session":{"remaining_percent":75.00000000000001,"resets_at":"2026-10-01T07:00:00Z"},"weekly":{"remaining_percent":40,"resets_at":"2026-10-05T00:00:00Z"}},"purchased":{"balance_usd":25}}"#;

    fn exchange(line: &'static str, body: &'static str) -> Exchange<'static> {
        Exchange::new(line, "application/json", body)
            .header("authorization", "Bearer synthetic-cloud-key")
    }

    #[tokio::test]
    async fn actual_http_all_ranges_scopes_and_both_balance_forms() {
        let requests = vec![
            exchange("GET /api/usage?range=24h&scope=self HTTP/1.1", HOURLY),
            exchange("GET /api/usage?range=7d&scope=team HTTP/1.1", WEEK),
            exchange("GET /api/usage?range=30d&scope=self HTTP/1.1", MONTH),
            exchange("GET /api/balance HTTP/1.1", CREDIT),
            exchange("GET /api/balance HTTP/1.1", LEGACY),
        ];
        run(requests, |client, base| async move {
            let key = "synthetic-cloud-key";
            let hours = usage_at(
                &client,
                &base,
                key,
                CloudUsageRange::Hours24,
                CloudUsageScope::Personal,
            )
            .await
            .unwrap();
            assert_eq!(hours.granularity, CloudUsageGranularity::Hour);
            assert_eq!(
                hours.totals.usage.unwrap().decimal,
                "0.012345678901234567890123"
            );
            assert_eq!(hours.buckets.len(), 2); // omitted intervals not fabricated
            let zero = &hours.buckets[0];
            assert!(!zero.partial);
            assert_eq!(zero.metrics.input_tokens, Some(0));
            assert_eq!(zero.metrics.output_tokens, None);
            assert_eq!(zero.metrics.usage.as_ref().unwrap().decimal, "0");
            assert!(hours.buckets[1].partial);
            assert_eq!(hours.buckets[1].metrics.usage, None);
            let week = usage_at(
                &client,
                &base,
                key,
                CloudUsageRange::Days7,
                CloudUsageScope::Team,
            )
            .await
            .unwrap();
            assert_eq!(week.scope, CloudUsageScope::Team);
            assert_eq!(week.granularity, CloudUsageGranularity::Day);
            assert_eq!(week.totals.usage, None);
            assert_eq!(week.totals.requests, 2);
            let month = usage_at(
                &client,
                &base,
                key,
                CloudUsageRange::Days30,
                CloudUsageScope::Personal,
            )
            .await
            .unwrap();
            assert_eq!(month.range, CloudUsageRange::Days30);
            assert!(month.buckets.is_empty());
            let credits = balance_at(&client, &base, key).await.unwrap();
            let IncludedCloudBalance::Credits {
                balance,
                allowance,
                period,
            } = credits.included
            else {
                panic!("expected credits")
            };
            assert_eq!(balance.decimal, "72.500000000000000000001");
            assert_eq!(allowance.decimal, "100");
            assert_eq!(period.until, "2026-10-15T09:30:00Z");
            assert_eq!(credits.purchased.decimal, "0");
            let legacy = balance_at(&client, &base, key).await.unwrap();
            let IncludedCloudBalance::Legacy { session, weekly } = legacy.included else {
                panic!("expected legacy")
            };
            assert_eq!(session.remaining_percent, "75.00000000000001");
            assert_eq!(weekly.resets_at, "2026-10-05T00:00:00Z");
            assert_eq!(legacy.purchased.unit, CurrencyUnit::Major);
        })
        .await;
    }

    #[test]
    fn malformed_or_wrong_scope_usage_is_not_success() {
        for body in [
            HOURLY.replace(r#""scope":"self""#, r#""scope":"team""#),
            HOURLY.replace("2026-09-30T02:00:00Z", "2026-09-30T03:00:00Z"),
            HOURLY.replace(r#""partial":true"#, r#""partial":false"#),
            HOURLY.replace(r#""request_count":8,"#, ""),
            HOURLY.replace("2026-10-01T02:30:00Z", "2026-10-01T02:30:00+02:00"),
        ] {
            let result = serde_json::from_str::<Usage>(&body)
                .map_err(|_| FAILURE)
                .and_then(|u| u.into_public(CloudUsageRange::Hours24, CloudUsageScope::Personal));
            assert_eq!(result, Err(FAILURE));
        }
    }

    #[test]
    fn malformed_balance_and_out_of_range_percent_are_rejected() {
        for body in [
            CREDIT.replace(r#""allowance_usd":100,"#, ""),
            LEGACY.replace("75.00000000000001", "100.0000000000000001"),
            LEGACY.replace("75.00000000000001", "-0.1"),
            LEGACY.replace("2026-10-01T07:00:00Z", "bad-time"),
        ] {
            let result = serde_json::from_str::<Balance>(&body)
                .map_err(|_| FAILURE)
                .and_then(Balance::into_public);
            assert_eq!(result, Err(FAILURE));
        }
        for (raw, expected) in [
            ("100.0", true),
            ("1e2", true),
            ("1.001e2", false),
            ("1e-100", true),
            ("0e100", true),
            ("-0.0", true),
            ("-1e-100", false),
        ] {
            let number = serde_json::from_str::<Number>(raw).unwrap();
            assert_eq!(valid_percent(&number), expected, "{raw}");
        }
    }

    #[tokio::test]
    async fn credentials_are_explicit_and_wrong_endpoint_is_rejected() {
        let client = reqwest::Client::new();
        assert_eq!(
            usage(
                &client,
                "",
                CloudUsageRange::Hours24,
                CloudUsageScope::Personal
            )
            .await,
            Err(Error::MissingCloudCredential(PROVIDER))
        );
        assert_eq!(
            balance_at(&client, "https://example.invalid", "synthetic-cloud-key").await,
            Err(FAILURE)
        );
    }
}
