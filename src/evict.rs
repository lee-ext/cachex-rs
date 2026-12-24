use std::fmt;
use std::sync::Arc;

/// Describes why a cache entry was removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EvictReason {
    /// The entry's TTL elapsed.
    Expired = 1,
    /// The entry was evicted to stay within `max_entries`.
    Capacity = 2,
    /// The entry was explicitly removed via `delete`, `clear`, or a zero TTL.
    Deleted = 3,
    /// A live entry was overwritten by `set` or `set_with_ttl`.
    Replaced = 4,
    /// A live entry was drained during `Cache::close` or `Drop`.
    Closed = 5,
}

impl EvictReason {
    /// Returns a human-readable name for the eviction reason.
    pub const fn as_str(self) -> &'static str {
        match self {
            EvictReason::Expired => "expired",
            EvictReason::Capacity => "capacity",
            EvictReason::Deleted => "deleted",
            EvictReason::Replaced => "replaced",
            EvictReason::Closed => "closed",
        }
    }
}

impl fmt::Display for EvictReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) type OnEvictFn<K, V> = Arc<dyn Fn(K, V, EvictReason) + Send + Sync>;

pub(crate) struct EvictedEntry<K, V> {
    pub(crate) key: K,
    pub(crate) value: V,
    pub(crate) reason: EvictReason,
}

impl<K, V> EvictedEntry<K, V> {
    pub(crate) fn notify_isolated(self, cb: &OnEvictFn<K, V>) {
        // Report through the panic hook, but keep processing the remaining entries.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cb(self.key, self.value, self.reason);
        }));
    }
}
