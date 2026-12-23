use std::fmt;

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

/// Trait implemented by cached value types `V` to release resources or run
/// delayed actions when an entry leaves an [`EvictCache`](crate::EvictCache).
///
/// `on_evict` is always invoked **outside** shard locks (safe to call back into
/// `EvictCache`) and is guaranteed to run at most once per stored entry.
///
/// # Warning
/// Do **not** perform synchronous slow or blocking operations (network I/O,
/// RPC calls, database writes, disk flushes) inside `on_evict`, as they will
/// stall the caller or delay the `<= 5ms` expiration scheduler. Offload slow
/// work to an async channel / worker thread, or configure
/// [`CacheBuilder::evict_workers`](crate::CacheBuilder::evict_workers) for
/// burst expirations.
pub trait Evictable {
    /// Called when the entry is evicted from the cache.
    fn on_evict(self, reason: EvictReason);
}

/// Compile-time eviction dispatch policy for [`Cache`](crate::Cache).
///
/// Using zero-sized types ([`NoEvict`] and [`CallEvictable`]) enables pure
/// static dispatch and compile-time dead-code elimination of eviction tracking
/// on plain [`Cache`](crate::Cache) instances.
pub trait EvictPolicy<V>: Send + Sync + Clone + Default + 'static {
    /// Whether eviction notifications are active for this policy.
    const ENABLED: bool;

    /// Invoked outside shard locks when an entry is evicted.
    fn on_evict(&self, value: V, reason: EvictReason);
}

/// Zero-sized eviction policy for plain [`Cache`](crate::Cache) (no callbacks).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoEvict;

impl<V> EvictPolicy<V> for NoEvict {
    const ENABLED: bool = false;

    #[inline(always)]
    fn on_evict(&self, _value: V, _reason: EvictReason) {}
}

/// Zero-sized eviction policy for [`EvictCache`](crate::EvictCache) that
/// statically dispatches to [`Evictable::on_evict`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CallEvictable;

impl<V: Evictable> EvictPolicy<V> for CallEvictable {
    const ENABLED: bool = true;

    #[inline(always)]
    fn on_evict(&self, value: V, reason: EvictReason) {
        value.on_evict(reason);
    }
}

/// Adapts a closure (`FnOnce(EvictReason) + Send + 'static`) to [`Evictable`],
/// allowing `EvictCache<K, EvictFunc>` to serve as a keyed delayed-task wheel.
///
/// Avoid synchronous slow or blocking work inside the closure; push slow work
/// to an async queue or configure
/// [`CacheBuilder::evict_workers`](crate::CacheBuilder::evict_workers).
pub struct EvictFunc(Box<dyn FnOnce(EvictReason) + Send + 'static>);

// SAFETY: `EvictFunc` never exposes a shared reference (`&F`) to the underlying
// closure; it is only invoked or dropped with exclusive ownership (`self` / `&mut self`).
// Therefore, sharing `&EvictFunc` across threads cannot cause data races even
// when the closure captures `Send + !Sync` types such as `mpsc::Sender`.
unsafe impl Sync for EvictFunc {}

impl EvictFunc {
    /// Creates an `EvictFunc` from a closure.
    pub fn new<F>(f: F) -> Self
    where
        F: FnOnce(EvictReason) + Send + 'static,
    {
        Self(Box::new(f))
    }
}

impl<F> From<F> for EvictFunc
where
    F: FnOnce(EvictReason) + Send + 'static,
{
    fn from(f: F) -> Self {
        Self::new(f)
    }
}

impl Evictable for EvictFunc {
    fn on_evict(self, reason: EvictReason) {
        (self.0)(reason);
    }
}

impl fmt::Debug for EvictFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EvictFunc(..)")
    }
}

pub(crate) struct EvictedEntry<V> {
    pub(crate) value: V,
    pub(crate) reason: EvictReason,
}
