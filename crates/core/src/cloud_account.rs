//! Relative account reporting and credit balances. These are distinct from
//! date-range organization reports and streamed token usage.
use crate::ReportedAmount;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloudUsageRange {
    Hours24,
    Days7,
    Days30,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloudUsageScope {
    Personal,
    Team,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloudUsageGranularity {
    Hour,
    Day,
}

/// All timestamps are provider-reported RFC 3339 UTC strings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CloudPeriod {
    pub from: String,
    pub until: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CloudUsageMetrics {
    pub requests: u64,
    /// Legacy plans omit monetary and token usage; absent is not zero.
    pub usage: Option<ReportedAmount>,
    pub input_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CloudUsageBucket {
    pub period: CloudPeriod,
    /// True for an in-progress interval, not a statement of data freshness.
    pub partial: bool,
    pub metrics: CloudUsageMetrics,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CloudUsageReport {
    pub range: CloudUsageRange,
    pub scope: CloudUsageScope,
    pub granularity: CloudUsageGranularity,
    pub period: CloudPeriod,
    pub totals: CloudUsageMetrics,
    pub buckets: Vec<CloudUsageBucket>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LegacyLimit {
    /// An exact decimal percentage (0–100), not a dollar amount.
    pub remaining_percent: String,
    pub resets_at: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum IncludedCloudBalance {
    Credits {
        balance: ReportedAmount,
        allowance: ReportedAmount,
        period: CloudPeriod,
    },
    Legacy {
        session: LegacyLimit,
        weekly: LegacyLimit,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CloudCreditBalance {
    pub included: IncludedCloudBalance,
    pub purchased: ReportedAmount,
}
