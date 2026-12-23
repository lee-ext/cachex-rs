use std::borrow::Borrow;
use std::hash::{BuildHasher, Hash, RandomState};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::config::{Config, Expiry};
use crate::evict::{CallEvictable, EvictPolicy, EvictReason, EvictedEntry, NoEvict};
use crate::shard::{Clock, Shard};

/// A [`Cache`] whose values implement [`Evictable`](crate::Evictable).
///
/// `V::on_evict` is statically dispatched and invoked outside shard locks
/// (exactly once per entry) on expiration, capacity eviction, deletion,
/// replacement, or `close()` / `Drop`. Use [`Cache::take`] to remove an entry
/// and transfer ownership without invoking `on_evict`.
pub type EvictCache<K, V> = Cache<K, V, CallEvictable>;

/// Builder for configuring and constructing a [`Cache`] or [`EvictCache`].
pub struct CacheBuilder<K, V, P = NoEvict> {
    cfg: Config,
    policy: P,
    _marker: PhantomData<fn(K, V)>,
}

impl<K, V, P: Default> Default for CacheBuilder<K, V, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, P> CacheBuilder<K, V, P> {
    /// Creates a new builder with default settings:
    /// - `shards`: 32
    /// - `tick_interval`: 1s
    /// - `wheel_size`: 3600 (1 hour at 1s tick)
    /// - `max_entries`: 0 (unbounded)
    /// - `default_ttl`: none
    pub fn new() -> Self
    where
        P: Default,
    {
        Self {
            cfg: Config::default(),
            policy: P::default(),
            _marker: PhantomData,
        }
    }

    /// Sets the number of cache shards.
    ///
    /// Values are rounded up to a power of two and clamped to `[1, 1024]`.
    /// Default is `32`.
    pub fn shards(mut self, n: usize) -> Self {
        self.cfg.shards = n;
        self
    }

    /// Sets the time wheel tick granularity. Default is `1s`.
    pub fn tick_interval(mut self, d: Duration) -> Self {
        self.cfg.tick_interval = d;
        self
    }

    /// Sets the number of slots in each shard's single-layer time wheel.
    ///
    /// Entries with TTL beyond `wheel_size * tick_interval` are stored in the
    /// overflow lazily-sorted buffer. Default is `3600` (1 hour at 1s tick).
    pub fn wheel_size(mut self, slots: usize) -> Self {
        self.cfg.wheel_size = slots;
        self
    }

    /// Sets an approximate maximum number of entries across the cache.
    ///
    /// When a shard reaches its quota, new inserts evict one entry using 5-key
    /// random sampling (expired first, then earliest-expiring, then oldest).
    /// `0` disables the limit (default).
    pub fn max_entries(mut self, n: usize) -> Self {
        self.cfg.max_entries = n;
        self
    }

    /// Sets the default TTL used by [`Cache::set`], [`Cache::set_nx`], and
    /// [`Cache::touch`] when no explicit TTL is provided.
    ///
    /// Pass a positive [`Duration`] or [`Expiry::Never`] / [`NO_TTL`](crate::NO_TTL).
    /// Passing `Duration::ZERO` panics in [`build`](Self::build).
    pub fn default_ttl(mut self, ttl: impl Into<Expiry>) -> Self {
        self.cfg.default_ttl = Some(ttl.into());
        self
    }

    /// Builds and starts the [`Cache`] with its single background expiration thread.
    pub fn build(self) -> Cache<K, V, P>
    where
        K: Eq + Hash + Clone + Send + Sync + 'static,
        V: Send + Sync + 'static,
        P: EvictPolicy<V>,
    {
        Cache::from_parts(self.cfg, self.policy, Clock::monotonic(), true)
    }

    #[cfg(test)]
    pub(crate) fn build_with_mock_clock(self, clock: Clock) -> Cache<K, V, P>
    where
        K: Eq + Hash + Clone + Send + Sync + 'static,
        V: Send + Sync + 'static,
        P: EvictPolicy<V>,
    {
        Cache::from_parts(self.cfg, self.policy, clock, false)
    }
}

pub(crate) struct CacheInner<K, V, P> {
    hasher: RandomState,
    pub(crate) shards: Box<[Shard<K, V, P>]>,
    mask: u64,
    clock: Clock,
    default_ttl: Option<Expiry>,
    closed: AtomicBool,
    stop_lock: Mutex<bool>,
    stop_cvar: Condvar,
}

/// A concurrent, sharded in-memory TTL cache and keyed delayed-task wheel.
///
/// Backed by per-shard `std::sync::RwLock`, a single-layer time wheel, and a
/// lazily-sorted overflow buffer driven by a single background OS thread.
///
/// Plain `Cache<K, V>` uses [`NoEvict`] (zero-sized) and incurs zero eviction
/// hook overhead. For values that implement [`Evictable`](crate::Evictable) and
/// require cleanup callbacks, use [`EvictCache<K, V>`].
///
/// Dropping `Cache` automatically calls [`close`](Self::close) to stop the
/// background thread and drain entries.
pub struct Cache<K, V, P = NoEvict>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    pub(crate) inner: Arc<CacheInner<K, V, P>>,
    close_once: Once,
    ticker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl<K, V, P> Default for Cache<K, V, P>
where
    K: Eq + Hash + Clone + Send + Sync + 'static,
    V: Send + Sync + 'static,
    P: EvictPolicy<V>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, P> Cache<K, V, P>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    /// Creates a new [`CacheBuilder`] to configure the cache.
    pub fn builder() -> CacheBuilder<K, V, P> {
        CacheBuilder::new()
    }

    /// Creates and starts a new `Cache` with default configuration.
    pub fn new() -> Self
    where
        K: Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        CacheBuilder::new().build()
    }

    fn from_parts(cfg: Config, policy: P, clock: Clock, spawn_ticker: bool) -> Self
    where
        K: Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        let cfg = cfg.normalize();
        let max_per_shard = if cfg.max_entries > 0 {
            1.max(cfg.max_entries.div_ceil(cfg.shards))
        } else {
            0
        };

        let mut shards = Vec::with_capacity(cfg.shards);
        for _ in 0..cfg.shards {
            shards.push(Shard::new(
                clock.clone(),
                &cfg,
                max_per_shard,
                policy.clone(),
            ));
        }

        let inner = Arc::new(CacheInner {
            hasher: RandomState::new(),
            shards: shards.into_boxed_slice(),
            mask: (cfg.shards - 1) as u64,
            clock,
            default_ttl: cfg.default_ttl,
            closed: AtomicBool::new(false),
            stop_lock: Mutex::new(false),
            stop_cvar: Condvar::new(),
        });

        let handle = if spawn_ticker {
            let bg = Arc::clone(&inner);
            let tick_interval = cfg.tick_interval;
            let h = thread::Builder::new()
                .name("cachex-ticker".into())
                .spawn(move || tick_loop(bg, tick_interval))
                .expect("cachex: failed to spawn background ticker thread");
            Some(h)
        } else {
            None
        };

        Self {
            inner,
            close_once: Once::new(),
            ticker_handle: Mutex::new(handle),
        }
    }

    #[inline]
    fn shard_for<Q>(&self, key: &Q) -> &Shard<K, V, P>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let h = self.inner.hasher.hash_one(key);
        &self.inner.shards[(h & self.inner.mask) as usize]
    }

    #[inline]
    fn require_default_ttl(&self) -> Expiry {
        self.inner.default_ttl.expect(
            "cachex: default TTL not configured; use CacheBuilder::default_ttl or *_with_ttl",
        )
    }

    /// Stores `key` with `value` using the cache's default TTL.
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn set(&self, key: K, value: V) {
        let ttl = self.require_default_ttl();
        self.set_with_ttl(key, value, ttl);
    }

    /// Stores `key` with `value` and an explicit `ttl`.
    ///
    /// Pass [`Expiry::Never`] / [`NO_TTL`](crate::NO_TTL) for entries that never expire.
    /// Passing `Duration::ZERO` treats the entry as immediately expired: it is
    /// not stored and any existing entry for `key` is deleted.
    pub fn set_with_ttl(&self, key: K, value: V, ttl: impl Into<Expiry>) {
        if self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        let shard = self.shard_for(&key);
        shard.set(key, value, ttl.into());
    }

    /// Stores `key` with `value` using the default TTL only if `key` is not
    /// currently present (or has already expired). Returns `true` if stored.
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn set_nx(&self, key: K, value: V) -> bool {
        let ttl = self.require_default_ttl();
        self.set_nx_with_ttl(key, value, ttl)
    }

    /// Stores `key` with `value` and an explicit `ttl` only if `key` is not
    /// currently present (or has already expired). Returns `true` if stored.
    ///
    /// Passing `Duration::ZERO` treats the entry as immediately expired and
    /// does not store it (returns `false`).
    pub fn set_nx_with_ttl(&self, key: K, value: V, ttl: impl Into<Expiry>) -> bool {
        if self.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        let shard = self.shard_for(&key);
        shard.set_nx(key, value, ttl.into())
    }

    /// Renews the expiration of an existing live `key` using the default TTL
    /// without replacing its value. Returns `true` if the key existed.
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn touch<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let ttl = self.require_default_ttl();
        self.touch_with_ttl(key, ttl)
    }

    /// Updates the TTL of an existing live `key` without replacing its value.
    ///
    /// Pass [`NO_TTL`](crate::NO_TTL) to remove expiration. Passing
    /// `Duration::ZERO` expires (deletes) the key immediately.
    /// Returns `true` if the key existed.
    pub fn touch_with_ttl<Q>(&self, key: &Q, ttl: impl Into<Expiry>) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        self.shard_for(key).touch(key, ttl.into())
    }

    /// Retrieves a cloned value for `key`, or `None` if absent, expired, or closed.
    pub fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
        V: Clone,
    {
        self.get_with_ttl(key).map(|(v, _)| v)
    }

    /// Retrieves a cloned value and its remaining [`Expiry`] for `key`.
    ///
    /// For entries that never expire, returns `Some((v, Expiry::Never))`.
    /// For absent or expired entries, returns `None`.
    pub fn get_with_ttl<Q>(&self, key: &Q) -> Option<(V, Expiry)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
        V: Clone,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        self.shard_for(key).get_with(key, Clone::clone)
    }

    /// Reads the value for `key` in-place under a shared shard read lock
    /// without cloning `V`.
    ///
    /// Keep `f` short and do not call mutating methods on the same `Cache`
    /// inside `f` (to avoid read-to-write lock deadlock on the same shard).
    pub fn get_with<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        self.shard_for(key).get_with(key, f).map(|(r, _)| r)
    }

    /// Reports whether `key` is currently present and not expired.
    pub fn has<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        self.shard_for(key).has(key)
    }

    /// Atomically removes and returns the live value for `key` without invoking
    /// eviction callbacks, transferring ownership back to the caller.
    ///
    /// If `key` is absent or already expired, returns `None` (and notifies
    /// `EvictReason::Expired` on [`EvictCache`] if a lazily expired entry was removed).
    pub fn take<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        self.shard_for(key).take(key)
    }

    /// Removes `key` from the cache.
    pub fn delete<Q>(&self, key: &Q)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        self.shard_for(key).delete(key);
    }

    /// Removes all entries and resets expiration state across all shards.
    pub fn clear(&self) {
        if self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        for shard in self.inner.shards.iter() {
            shard.clear(EvictReason::Deleted);
        }
    }

    /// Returns the approximate number of entries across all shards in O(shards)
    /// time. Expired entries are removed proactively by the time wheel and
    /// lazily on read.
    pub fn len(&self) -> usize {
        if self.inner.closed.load(Ordering::Acquire) {
            return 0;
        }
        self.inner.shards.iter().map(|s| s.len()).sum()
    }

    /// Returns `true` if the cache currently contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns an iterator over all live `(K, V)` pairs across all shards.
    ///
    /// Each shard is snapshotted lazily under a read lock so user iteration
    /// never holds shard locks.
    pub fn iter(&self) -> CacheIter<'_, K, V, P>
    where
        V: Clone,
    {
        CacheIter {
            cache: self,
            shard_idx: 0,
            current: Vec::new().into_iter(),
        }
    }

    /// Stops the background expiration thread, clears all shards, and waits for
    /// cleanup to complete.
    ///
    /// On [`EvictCache`], remaining entries are drained and notified with
    /// [`EvictReason::Closed`] (or [`EvictReason::Expired`] if already past their TTL).
    /// Calling `close` more than once is safe and idempotent.
    pub fn close(&self) {
        self.close_once.call_once(|| {
            self.inner.closed.store(true, Ordering::Release);
            {
                let mut stop = self
                    .inner
                    .stop_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *stop = true;
                self.inner.stop_cvar.notify_all();
            }
            if let Some(handle) = self
                .ticker_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = handle.join();
            }
            for shard in self.inner.shards.iter() {
                shard.close();
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn tick_now(&self) {
        let now = self.inner.clock.now_ns();
        let mut evict_buf = Vec::new();
        for shard in self.inner.shards.iter() {
            shard.on_tick(now, &mut evict_buf);
        }
    }
}

impl<K, V, P> Drop for Cache<K, V, P>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    fn drop(&mut self) {
        self.close();
    }
}

/// Iterator over live key-value pairs returned by [`Cache::iter`].
pub struct CacheIter<'a, K, V, P = NoEvict>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    cache: &'a Cache<K, V, P>,
    shard_idx: usize,
    current: std::vec::IntoIter<(K, V)>,
}

impl<'a, K, V, P> Iterator for CacheIter<'a, K, V, P>
where
    K: Eq + Hash + Clone,
    V: Clone,
    P: EvictPolicy<V>,
{
    type Item = (K, V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.cache.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        loop {
            if let Some(item) = self.current.next() {
                return Some(item);
            }
            if self.shard_idx >= self.cache.inner.shards.len() {
                return None;
            }
            let snap = self.cache.inner.shards[self.shard_idx].snapshot();
            self.shard_idx += 1;
            self.current = snap.into_iter();
        }
    }
}

fn tick_loop<K, V, P>(inner: Arc<CacheInner<K, V, P>>, tick_interval: Duration)
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    let mut evict_buf: Vec<EvictedEntry<V>> = Vec::new();
    let mut next_tick = Instant::now() + tick_interval;

    loop {
        let now_instant = Instant::now();
        if let Some(wait) = next_tick.checked_duration_since(now_instant) {
            let guard = inner.stop_lock.lock().unwrap_or_else(|e| e.into_inner());
            if *guard {
                return;
            }
            let (guard, _) = inner
                .stop_cvar
                .wait_timeout(guard, wait)
                .unwrap_or_else(|e| e.into_inner());
            if *guard {
                return;
            }
        } else if inner.closed.load(Ordering::Acquire) {
            return;
        }

        // Advance next_tick without drifting, and catch up if delayed.
        let now_instant = Instant::now();
        while next_tick <= now_instant {
            next_tick += tick_interval;
        }

        if inner.closed.load(Ordering::Acquire) {
            return;
        }

        let now_ns = inner.clock.now_ns();
        for shard in inner.shards.iter() {
            if inner.closed.load(Ordering::Acquire) {
                return;
            }
            shard.on_tick(now_ns, &mut evict_buf);
        }
    }
}
