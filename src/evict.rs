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

/// Trait implemented by cached value types `V` to release resources or run
/// delayed actions when an entry leaves the cache.
///
/// Enable invocation via [`CacheBuilder::evictable`](crate::CacheBuilder::evictable).
///
/// `on_evict` is always invoked **outside** shard locks (safe to call back into
/// `Cache`) and is guaranteed to run at most once per stored entry. Keep
/// `on_evict` lightweight and non-blocking; offload slow I/O to a worker pool or
/// async channel.
pub trait Evictable {
    /// Called when the entry is evicted from the cache.
    fn on_evict(self, reason: EvictReason);
}

/// Adapts a closure (`FnOnce(EvictReason) + Send + 'static`) to [`Evictable`],
/// allowing `Cache<K, EvictFunc>` to serve as a keyed delayed-task wheel.
pub struct EvictFunc(Option<Box<dyn FnOnce(EvictReason) + Send + 'static>>);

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
        Self(Some(Box::new(f)))
    }

    /// Creates a no-op `EvictFunc` that does nothing on eviction.
    pub fn noop() -> Self {
        Self(None)
    }
}

impl Default for EvictFunc {
    fn default() -> Self {
        Self::noop()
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
        if let Some(f) = self.0 {
            f(reason);
        }
    }
}

impl fmt::Debug for EvictFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvictFunc")
            .field("active", &self.0.is_some())
            .finish()
    }
}

pub(crate) struct EvictedEntry<V> {
    pub(crate) value: V,
    pub(crate) reason: EvictReason,
}

pub(crate) enum EvictHook<V> {
    None,
    FnPtr(fn(V, EvictReason)),
    Callback(Arc<dyn Fn(V, EvictReason) + Send + Sync>),
}

impl<V> Clone for EvictHook<V> {
    fn clone(&self) -> Self {
        match self {
            EvictHook::None => EvictHook::None,
            EvictHook::FnPtr(f) => EvictHook::FnPtr(*f),
            EvictHook::Callback(cb) => EvictHook::Callback(Arc::clone(cb)),
        }
    }
}

impl<V> EvictHook<V> {
    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self, EvictHook::None)
    }

    #[inline]
    pub(crate) fn notify(&self, value: V, reason: EvictReason) {
        match self {
            EvictHook::None => {}
            EvictHook::FnPtr(f) => f(value, reason),
            EvictHook::Callback(cb) => cb(value, reason),
        }
    }
}
