use std::time::Duration;

/// Sentinel value indicating that a cache entry never expires (alias for [`Expiry::Never`]).
///
/// Passing `Duration::ZERO` (i.e. `Expiry::After(Duration::ZERO)`) via
/// [`Cache::with_ttl`](crate::Cache::with_ttl) treats the entry as immediately
/// expired (`set` / `touch` / `touch_if` delete any matching existing entry;
/// `set_if` returns `false` without storing or deleting).
pub const NO_TTL: Expiry = Expiry::Never;

pub(crate) const DEFAULT_SHARDS: usize = 32;
pub(crate) const MAX_SHARDS: usize = 1024;
pub(crate) const DEFAULT_WHEEL_SIZE: usize = 3600; // 3600 x 1s = 1 hour near-term wheel window
pub(crate) const FIXED_TICK_MS: u64 = 1000; // fixed 1s time-wheel tick interval
pub(crate) const SUB_TICK_MS: u64 = 5; // 5ms sub-wheel granularity (<= 5ms precision)
pub(crate) const SUB_WHEEL_SLOTS: usize = (FIXED_TICK_MS / SUB_TICK_MS) as usize + 1; // 201 slots covering [0..1000ms]
pub(crate) const EVICT_WORKER_CHUNK_SIZE: usize = 128; // max items per batch sent to an eviction worker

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

/// Configuration for building a [`Cache`](crate::Cache).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub(crate) shards: usize,
    pub(crate) wheel_size: usize,
    pub(crate) max_entries: usize,
    pub(crate) default_ttl: Option<Expiry>,
    pub(crate) evict_workers: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shards: DEFAULT_SHARDS,
            wheel_size: DEFAULT_WHEEL_SIZE,
            max_entries: 0,
            default_ttl: None,
            evict_workers: 0,
        }
    }
}

impl Config {
    pub(crate) fn normalize(mut self) -> Self {
        self.shards = normalize_shards(self.shards);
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
