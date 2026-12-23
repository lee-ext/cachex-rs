use std::time::Duration;

/// Sentinel value indicating that a cache entry never expires (alias for [`Expiry::Never`]).
///
/// Passing `Duration::ZERO` (i.e. `Expiry::After(Duration::ZERO)`) to `*_with_ttl`
/// methods treats the entry as immediately expired (not stored / deletes any
/// existing entry).
pub const NO_TTL: Expiry = Expiry::Never;

pub(crate) const DEFAULT_SHARDS: usize = 32;
pub(crate) const MAX_SHARDS: usize = 1024;
pub(crate) const DEFAULT_TICK_INTERVAL: Duration = Duration::from_secs(1);
pub(crate) const DEFAULT_WHEEL_SIZE: usize = 3600;

/// Expiration policy for a cache entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expiry {
    /// Entry never expires (equivalent to [`NO_TTL`]).
    Never,
    /// Entry expires after the given duration.
    ///
    /// A zero duration (`Duration::ZERO`) treats the entry as immediately
    /// expired (not stored, or deletes an existing entry).
    After(Duration),
}

impl Expiry {
    /// Returns `true` if this expiry represents an immediately expired entry (`Duration::ZERO`).
    #[inline]
    pub(crate) fn is_immediate_expire(self) -> bool {
        matches!(self, Expiry::After(d) if d.is_zero())
    }
}

impl From<Duration> for Expiry {
    #[inline]
    fn from(d: Duration) -> Self {
        Expiry::After(d)
    }
}

impl From<Option<Duration>> for Expiry {
    #[inline]
    fn from(opt: Option<Duration>) -> Self {
        match opt {
            Some(d) => Expiry::After(d),
            None => Expiry::Never,
        }
    }
}

/// Configuration for building a [`Cache`](crate::Cache).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub(crate) shards: usize,
    pub(crate) tick_interval: Duration,
    pub(crate) wheel_size: usize,
    pub(crate) max_entries: usize,
    pub(crate) default_ttl: Option<Expiry>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shards: DEFAULT_SHARDS,
            tick_interval: DEFAULT_TICK_INTERVAL,
            wheel_size: DEFAULT_WHEEL_SIZE,
            max_entries: 0,
            default_ttl: None,
        }
    }
}

impl Config {
    pub(crate) fn normalize(mut self) -> Self {
        self.shards = normalize_shards(self.shards);
        if self.tick_interval.is_zero() {
            self.tick_interval = DEFAULT_TICK_INTERVAL;
        }
        if self.wheel_size == 0 {
            self.wheel_size = DEFAULT_WHEEL_SIZE;
        }
        if let Some(Expiry::After(d)) = self.default_ttl
            && d.is_zero()
        {
            panic!("cachex: invalid default TTL; must be > 0 or NO_TTL");
        }
        self
    }
}

pub(crate) fn normalize_shards(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    if n >= MAX_SHARDS {
        return MAX_SHARDS;
    }
    n.next_power_of_two()
}
