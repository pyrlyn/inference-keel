//! Organization reporting contracts, separate from per-response usage.
use crate::{Error, Provider};

const DAY: i64 = 86_400;

/// Inclusive start and exclusive end in Unix seconds, aligned to midnight UTC.
/// Both adapters support daily reports of at most 31 days.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReportRange {
    start: i64,
    end: i64,
}
impl ReportRange {
    pub fn new(start: i64, end: i64) -> Result<Self, Error> {
        if start < 0
            || end > 253_402_214_400
            || start % DAY != 0
            || end % DAY != 0
            || end
                .checked_sub(start)
                .is_none_or(|span| !(DAY..=31 * DAY).contains(&span))
        {
            return Err(Error::InvalidReportRange);
        }
        Ok(Self { start, end })
    }
    pub fn start(self) -> i64 {
        self.start
    }
    pub fn end(self) -> i64 {
        self.end
    }
    pub fn contains(self, start: i64, end: i64) -> bool {
        start >= self.start
            && end <= self.end
            && start % DAY == 0
            && end % DAY == 0
            && end.checked_sub(start) == Some(DAY)
    }
}

/// Cursor is opaque to the SDK. Return it unchanged to the same report method.
pub fn validate_report_cursor(cursor: Option<&str>) -> Result<(), Error> {
    if cursor.is_some_and(|s| s.is_empty() || s.len() > 8192 || s.chars().any(char::is_control)) {
        return Err(Error::InvalidReportCursor);
    }
    Ok(())
}

/// Do not silently return partial results if a page claims to have a successor
/// but omits the token, or if the server returns the same cursor again.
pub fn report_next_page(
    provider: Provider,
    has_more: bool,
    next: Option<String>,
    previous: Option<&str>,
) -> Result<Option<String>, Error> {
    if has_more != next.is_some()
        || validate_report_cursor(next.as_deref()).is_err()
        || (has_more && next.as_deref() == previous)
    {
        return Err(Error::RequestFailed(provider));
    }
    Ok(next)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReportPage<T> {
    pub rows: Vec<T>,
    pub next_page: Option<String>,
    /// Provider-reported freshness as RFC 3339. Unknown is not complete.
    pub data_refreshed_at: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AccountUsageRow {
    pub start: i64,
    pub end: i64,
    /// OpenAI reports total input (including cached); absent otherwise.
    pub input_tokens: Option<u64>,
    pub uncached_input_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_write_input_tokens: Option<u64>,
    pub cache_creation_5m_input_tokens: Option<u64>,
    pub cache_creation_1h_input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub requests: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CurrencyUnit {
    /// Amount in currency's major units (e.g. USD).
    Major,
    /// Amount in currency's minor units (e.g. cents).
    Minor,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReportedAmount {
    /// Preserve exact provider decimal (possibly exponent notation); never f64.
    pub decimal: String,
    pub currency: String,
    pub unit: CurrencyUnit,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AccountCostRow {
    pub start: i64,
    pub end: i64,
    pub amount: Option<ReportedAmount>,
    pub list_amount: Option<ReportedAmount>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_ranges_and_broken_pagination() {
        assert!(ReportRange::new(0, DAY).unwrap().contains(0, DAY));
        for (a, b) in [
            (-DAY, 0),
            (0, 0),
            (DAY, 0),
            (1, DAY),
            (0, 32 * DAY),
            (i64::MIN, i64::MAX),
        ] {
            assert_eq!(ReportRange::new(a, b), Err(Error::InvalidReportRange));
        }
        assert_eq!(
            validate_report_cursor(Some(
                "x
"
            )),
            Err(Error::InvalidReportCursor)
        );
        let p = Provider::OpenAi;
        for (more, next, prev) in [
            (true, None, None),
            (false, Some("x"), None),
            (true, Some("x"), Some("x")),
        ] {
            assert_eq!(
                report_next_page(p, more, next.map(str::to_owned), prev),
                Err(Error::RequestFailed(p))
            );
        }
        assert_eq!(
            report_next_page(p, true, Some("a+/=?&".into()), None),
            Ok(Some("a+/=?&".into()))
        );
    }
}
