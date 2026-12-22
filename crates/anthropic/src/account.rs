//! Claude organization analytics (beta); separate reporting credential.
use chrono::{DateTime, SecondsFormat, Utc};
use inference_keel_core::{
    AccountCostRow, AccountUsageRow, CurrencyUnit, Error, Provider, ReportPage, ReportRange,
    ReportedAmount, report_next_page, validate_report_cursor,
};
use serde::Deserialize;

const PROVIDER: Provider = Provider::Anthropic;
const FAILURE: Error = Error::RequestFailed(PROVIDER);
const VERSION: &str = "2026-10-21";
const BETA: &str = "analytics-usage-cost-2026-08-24";

#[derive(Deserialize)]
struct Page<T> {
    data: Vec<T>,
    has_more: bool,
    next_page: Option<String>,
    data_refreshed_at: Option<String>,
}
#[derive(Deserialize)]
struct UsageRow {
    starting_at: String,
    ending_at: String,
    usage: Usage,
}
#[derive(Deserialize)]
struct Usage {
    uncached_input_tokens: Option<u64>,
    cache_creation: Option<CacheCreation>,
    cache_read_input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    requests: Option<u64>,
}
#[derive(Deserialize)]
struct CacheCreation {
    ephemeral_5m_input_tokens: Option<u64>,
    ephemeral_1h_input_tokens: Option<u64>,
}
#[derive(Deserialize)]
struct CostRow {
    starting_at: String,
    ending_at: String,
    cost: Cost,
}
#[derive(Deserialize)]
struct Cost {
    amount: Option<String>,
    list_amount: Option<String>,
    currency: String,
}

fn timestamp(s: &str) -> Result<i64, Error> {
    let parsed = DateTime::parse_from_rfc3339(s).map_err(|_| FAILURE)?;
    if parsed.timestamp_subsec_nanos() != 0 {
        return Err(FAILURE);
    }
    Ok(parsed.timestamp())
}
fn format_timestamp(t: i64) -> Result<String, Error> {
    Ok(DateTime::<Utc>::from_timestamp(t, 0)
        .ok_or(Error::InvalidReportRange)?
        .to_rfc3339_opts(SecondsFormat::Secs, true))
}
fn bounds(start: &str, end: &str, range: ReportRange) -> Result<(i64, i64), Error> {
    let (start, end) = (timestamp(start)?, timestamp(end)?);
    if !range.contains(start, end) {
        return Err(FAILURE);
    }
    Ok((start, end))
}
fn amount(decimal: String, currency: &str) -> Result<ReportedAmount, Error> {
    // Exact decimal strings in cents; reject nonnumeric data rather than round.
    let raw = decimal.strip_prefix('-').unwrap_or(&decimal);
    let (whole, fraction) = raw.split_once('.').unwrap_or((raw, ""));
    if currency != "USD"
        || whole.is_empty()
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || !fraction.bytes().all(|b| b.is_ascii_digit())
        || (raw.contains('.') && fraction.is_empty())
    {
        return Err(FAILURE);
    }
    Ok(ReportedAmount {
        decimal,
        currency: currency.into(),
        unit: CurrencyUnit::Minor,
    })
}
async fn fetch<T: serde::de::DeserializeOwned>(
    http: &reqwest::Client,
    endpoint: &str,
    admin_key: &str,
    range: ReportRange,
    cursor: Option<&str>,
) -> Result<Page<T>, Error> {
    validate_report_cursor(cursor)?;
    if range.start() < 1_767_225_600 {
        return Err(Error::InvalidReportRange);
    }
    let mut key = reqwest::header::HeaderValue::from_str(admin_key)
        .ok()
        .filter(|k| !k.as_bytes().iter().all(u8::is_ascii_whitespace))
        .ok_or(Error::MissingAdminCredential(PROVIDER))?;
    key.set_sensitive(true);
    let mut url = reqwest::Url::parse(endpoint).map_err(|_| FAILURE)?;
    let loopback = url.scheme() == "http"
        && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    if (url.scheme() != "https" && !loopback)
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(FAILURE);
    }
    url.query_pairs_mut()
        .append_pair("starting_at", &format_timestamp(range.start())?)
        .append_pair("ending_at", &format_timestamp(range.end())?)
        .append_pair("time_bucket_width", "1d")
        .append_pair("order_by", "time")
        .append_pair("order", "asc")
        .append_pair("limit", "100");
    if let Some(cursor) = cursor {
        url.query_pairs_mut().append_pair("page", cursor);
    }
    let raw = inference_keel_http::report_bytes(
        http.get(url)
            .header("x-api-key", key)
            .header("anthropic-version", VERSION)
            .header("anthropic-beta", BETA)
            .header("user-agent", "inference-keel/0.1.0"),
        PROVIDER,
    )
    .await?;
    serde_json::from_slice(&raw).map_err(|_| FAILURE)
}
fn rows<T, U>(
    page: Page<T>,
    cursor: Option<&str>,
    convert: impl FnMut(T) -> Result<U, Error>,
) -> Result<ReportPage<U>, Error> {
    let next_page = report_next_page(PROVIDER, page.has_more, page.next_page, cursor)?;
    if let Some(ref raw) = page.data_refreshed_at {
        DateTime::parse_from_rfc3339(raw).map_err(|_| FAILURE)?;
    }
    let data_refreshed_at = page.data_refreshed_at;
    Ok(ReportPage {
        rows: page
            .data
            .into_iter()
            .map(convert)
            .collect::<Result<_, _>>()?,
        next_page,
        data_refreshed_at,
    })
}
pub async fn usage(
    http: &reqwest::Client,
    endpoint: &str,
    admin_key: &str,
    range: ReportRange,
    cursor: Option<&str>,
) -> Result<ReportPage<AccountUsageRow>, Error> {
    rows(
        fetch::<UsageRow>(http, endpoint, admin_key, range, cursor).await?,
        cursor,
        |row| {
            let (start, end) = bounds(&row.starting_at, &row.ending_at, range)?;
            let m = row.usage;
            Ok(AccountUsageRow {
                start,
                end,
                input_tokens: None,
                uncached_input_tokens: m.uncached_input_tokens,
                cache_read_input_tokens: m.cache_read_input_tokens,
                cache_write_input_tokens: None,
                cache_creation_5m_input_tokens: m
                    .cache_creation
                    .as_ref()
                    .and_then(|c| c.ephemeral_5m_input_tokens),
                cache_creation_1h_input_tokens: m
                    .cache_creation
                    .as_ref()
                    .and_then(|c| c.ephemeral_1h_input_tokens),
                output_tokens: m.output_tokens,
                total_tokens: m.total_tokens,
                requests: m.requests,
            })
        },
    )
}
pub async fn costs(
    http: &reqwest::Client,
    endpoint: &str,
    admin_key: &str,
    range: ReportRange,
    cursor: Option<&str>,
) -> Result<ReportPage<AccountCostRow>, Error> {
    rows(
        fetch::<CostRow>(http, endpoint, admin_key, range, cursor).await?,
        cursor,
        |row| {
            let (start, end) = bounds(&row.starting_at, &row.ending_at, range)?;
            let m = row.cost;
            Ok(AccountCostRow {
                start,
                end,
                amount: m.amount.map(|v| amount(v, &m.currency)).transpose()?,
                list_amount: m.list_amount.map(|v| amount(v, &m.currency)).transpose()?,
            })
        },
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_fractional_cents_and_zero() {
        assert_eq!(
            amount("0.000001".into(), "USD").unwrap(),
            ReportedAmount {
                decimal: "0.000001".into(),
                currency: "USD".into(),
                unit: CurrencyUnit::Minor
            }
        );
        assert!(amount("0.000000".into(), "USD").is_ok());
        assert!(amount("NaN".into(), "USD").is_err());
    }
}

#[cfg(test)]
mod http_tests {
    use super::*;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
        time::{Duration, timeout},
    };

    async fn fixture(
        listener: TcpListener,
        cases: Vec<(&'static str, Option<&'static str>, &'static str)>,
    ) {
        for (path, cursor, response) in cases {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            while !bytes.ends_with(b"\r\n\r\n") {
                let mut buf = [0; 1024];
                let n = socket.read(&mut buf).await.unwrap();
                assert!(n > 0);
                bytes.extend_from_slice(&buf[..n]);
                assert!(bytes.len() < 16384);
            }
            let request = std::str::from_utf8(&bytes).unwrap();
            let mut line = request.lines().next().unwrap().split_whitespace();
            assert_eq!(line.next(), Some("GET"));
            let url =
                reqwest::Url::parse(&format!("http://localhost{}", line.next().unwrap())).unwrap();
            assert_eq!(url.path(), path);
            assert_eq!(
                url.query_pairs()
                    .find(|(k, _)| k == "page")
                    .map(|(_, v)| v.into_owned()),
                cursor.map(str::to_owned)
            );
            let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();

            assert_eq!(
                q.get("starting_at").map(String::as_str),
                Some("2026-09-01T00:00:00Z")
            );
            assert_eq!(
                q.get("ending_at").map(String::as_str),
                Some("2026-09-03T00:00:00Z")
            );
            assert_eq!(q.get("time_bucket_width").map(String::as_str), Some("1d"));
            for h in [
                "x-api-key: synthetic-admin",
                "anthropic-version: 2026-10-21",
                "anthropic-beta: analytics-usage-cost-2026-08-24",
            ] {
                assert!(request.lines().any(|line| line.eq_ignore_ascii_case(h)));
            }

            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    }

    #[tokio::test]
    async fn actual_http_usage_pagination_and_cost_request() {
        timeout(Duration::from_secs(5),async {
            let listener=TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base=format!("http://{}",listener.local_addr().unwrap());

            let usage_path="/v1/organizations/analytics/usage";
            let cost_path="/v1/organizations/analytics/cost";
            let first=r#"{"data":[{"starting_at":"2026-09-01T00:00:00Z","ending_at":"2026-09-02T00:00:00Z","group":{},"usage":{"uncached_input_tokens":0,"output_tokens":2,"requests":1}}],"has_more":true,"next_page":"a+/=?&","data_refreshed_at":"2026-09-03T00:00:00.123Z"}"#;
            let second=r#"{"data":[],"has_more":false,"next_page":null,"data_refreshed_at":null}"#;
            let bill=r#"{"data":[{"starting_at":"2026-09-01T00:00:00Z","ending_at":"2026-09-02T00:00:00Z","group":{},"cost":{"amount":"0.000001","currency":"USD"}}],"has_more":false,"next_page":null,"data_refreshed_at":null}"#;

            let server=tokio::spawn(fixture(listener,vec![(usage_path,None,first),(usage_path,Some("a+/=?&"),second),(cost_path,None,bill)]));
            let client=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap();
            let range=ReportRange::new(1788220800,1788393600).unwrap();
            let page=usage(&client,&format!("{base}{usage_path}"),"synthetic-admin",range,None).await.unwrap();
            assert_eq!(page.rows.len(),1);

            assert_eq!(page.rows[0].uncached_input_tokens,Some(0));
            assert_eq!(page.data_refreshed_at.as_deref(),Some("2026-09-03T00:00:00.123Z"));

            assert_eq!(page.rows[0].cache_read_input_tokens,None);
            let page2=usage(&client,&format!("{base}{usage_path}"),"synthetic-admin",range,page.next_page.as_deref()).await.unwrap();
            assert!(page2.rows.is_empty() && page2.next_page.is_none());
            let cost=costs(&client,&format!("{base}{cost_path}"),"synthetic-admin",range,None).await.unwrap();
            let row=&cost.rows[0];
            assert_eq!(row.list_amount,None);

            assert_eq!(row.amount.as_ref().unwrap().decimal,"0.000001");
            assert_eq!(row.amount.as_ref().unwrap().unit,CurrencyUnit::Minor);

            server.await.unwrap();
        }).await.unwrap();
    }
}
