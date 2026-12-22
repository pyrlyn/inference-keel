//! Organization completions usage and costs using the distinct admin credential.
use inference_keel_core::{
    AccountCostRow, AccountUsageRow, CurrencyUnit, Error, Provider, ReportPage, ReportRange,
    ReportedAmount, report_next_page, validate_report_cursor,
};
use serde::Deserialize;

const PROVIDER: Provider = Provider::OpenAi;
const FAILURE: Error = Error::RequestFailed(PROVIDER);

#[derive(Deserialize)]
struct Page<T> {
    data: Vec<Bucket<T>>,
    has_more: bool,
    next_page: Option<String>,
}
#[derive(Deserialize)]
struct Bucket<T> {
    start_time: i64,
    end_time: i64,
    results: Vec<T>,
}
#[derive(Deserialize)]
struct Usage {
    input_tokens: Option<u64>,
    input_cached_tokens: Option<u64>,
    input_cache_write_tokens: Option<u64>,
    output_tokens: Option<u64>,
    num_model_requests: Option<u64>,
}
#[derive(Deserialize)]
struct Amount {
    value: serde_json::Number,
    currency: String,
}
impl Amount {
    fn reported(self) -> Result<ReportedAmount, Error> {
        if self.currency.len() != 3 || !self.currency.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Err(FAILURE);
        }
        Ok(ReportedAmount {
            decimal: self.value.to_string(),
            currency: self.currency,
            unit: CurrencyUnit::Major,
        })
    }
}
#[derive(Deserialize)]
struct Cost {
    amount: Option<Amount>,
    list_amount: Option<Amount>,
}

async fn fetch<T: serde::de::DeserializeOwned>(
    http: &reqwest::Client,
    endpoint: &str,
    admin_key: &str,
    range: ReportRange,
    cursor: Option<&str>,
) -> Result<Page<T>, Error> {
    validate_report_cursor(cursor)?;
    if admin_key.trim().is_empty() {
        return Err(Error::MissingAdminCredential(PROVIDER));
    }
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
        .append_pair("start_time", &range.start().to_string())
        .append_pair("end_time", &range.end().to_string())
        .append_pair("bucket_width", "1d")
        .append_pair("limit", "7");
    if let Some(cursor) = cursor {
        url.query_pairs_mut().append_pair("page", cursor);
    }
    let raw =
        inference_keel_http::report_bytes(http.get(url).bearer_auth(admin_key), PROVIDER).await?;
    serde_json::from_slice(&raw).map_err(|_| FAILURE)
}

fn rows<T, U>(
    page: Page<T>,
    range: ReportRange,
    cursor: Option<&str>,
    mut translate: impl FnMut(i64, i64, T) -> Result<U, Error>,
) -> Result<ReportPage<U>, Error> {
    let next_page = report_next_page(PROVIDER, page.has_more, page.next_page, cursor)?;
    let mut rows = Vec::new();
    for b in page.data {
        if !range.contains(b.start_time, b.end_time) {
            return Err(FAILURE);
        }
        for row in b.results {
            rows.push(translate(b.start_time, b.end_time, row)?);
        }
    }
    Ok(ReportPage {
        rows,
        next_page,
        data_refreshed_at: None,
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
        fetch::<Usage>(http, endpoint, admin_key, range, cursor).await?,
        range,
        cursor,
        |start, end, m| {
            Ok(AccountUsageRow {
                start,
                end,
                input_tokens: m.input_tokens,
                uncached_input_tokens: None,
                cache_read_input_tokens: m.input_cached_tokens,
                cache_write_input_tokens: m.input_cache_write_tokens,
                cache_creation_5m_input_tokens: None,
                cache_creation_1h_input_tokens: None,
                output_tokens: m.output_tokens,
                total_tokens: None,
                requests: m.num_model_requests,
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
        fetch::<Cost>(http, endpoint, admin_key, range, cursor).await?,
        range,
        cursor,
        |start, end, m| {
            Ok(AccountCostRow {
                start,
                end,
                amount: m.amount.map(Amount::reported).transpose()?,
                list_amount: m.list_amount.map(Amount::reported).transpose()?,
            })
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn currency_decimal_preserves_precision() {
        let a: Amount =
            serde_json::from_str(r#"{"value":0.12345678901234567890123456789,"currency":"usd"}"#)
                .unwrap();
        assert_eq!(
            a.reported().unwrap().decimal,
            "0.12345678901234567890123456789"
        );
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

            assert_eq!(q.get("start_time").map(String::as_str), Some("1788220800"));
            assert_eq!(q.get("end_time").map(String::as_str), Some("1788393600"));
            assert_eq!(q.get("bucket_width").map(String::as_str), Some("1d"));
            assert!(
                request
                    .lines()
                    .any(|h| h.eq_ignore_ascii_case("authorization: Bearer synthetic-admin"))
            );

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

            let usage_path="/v1/organization/usage/completions";
            let cost_path="/v1/organization/costs";
            let first=r#"{"data":[{"start_time":1788220800,"end_time":1788307200,"results":[{"input_tokens":0,"output_tokens":2,"num_model_requests":1}]}],"has_more":true,"next_page":"a+/=?&"}"#;
            let second=r#"{"data":[{"start_time":1788307200,"end_time":1788393600,"results":[]}],"has_more":false,"next_page":null}"#;
            let bill=r#"{"data":[{"start_time":1788220800,"end_time":1788307200,"results":[{"amount":{"value":0.00000000000000000000123,"currency":"usd"}}]}],"has_more":false,"next_page":null}"#;

            let server=tokio::spawn(fixture(listener,vec![(usage_path,None,first),(usage_path,Some("a+/=?&"),second),(cost_path,None,bill)]));
            let client=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap();
            let range=ReportRange::new(1788220800,1788393600).unwrap();
            let page=usage(&client,&format!("{base}{usage_path}"),"synthetic-admin",range,None).await.unwrap();
            assert_eq!(page.rows.len(),1);

            assert_eq!(page.rows[0].input_tokens,Some(0));
            assert_eq!(page.data_refreshed_at,None);

            assert_eq!(page.rows[0].cache_read_input_tokens,None);
            let page2=usage(&client,&format!("{base}{usage_path}"),"synthetic-admin",range,page.next_page.as_deref()).await.unwrap();
            assert!(page2.rows.is_empty() && page2.next_page.is_none());
            let cost=costs(&client,&format!("{base}{cost_path}"),"synthetic-admin",range,None).await.unwrap();
            let row=&cost.rows[0];
            assert_eq!(row.list_amount,None);

            assert_eq!(row.amount.as_ref().unwrap().decimal,"0.00000000000000000000123");
            assert_eq!(row.amount.as_ref().unwrap().unit,CurrencyUnit::Major);

            server.await.unwrap();
        }).await.unwrap();
    }
}
