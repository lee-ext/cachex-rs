use std::borrow::Borrow;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash, RandomState};
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::config::{Config, EVICT_WORKER_CHUNK_SIZE, Expiry, FIXED_TICK_MS};
use crate::evict::{CallEvictable, EvictPolicy, EvictReason, EvictedEntry, NoEvict};
use crate::shard::{Clock, Shard};
use crate::wheel::SLOT_SHRINK_CAP_THRESHOLD;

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
    /// - `wheel_size`: 3600 (1 hour at fixed 1s tick, paired with a 5ms bitset sub-wheel)
    /// - `max_entries`: 0 (unbounded)
    /// - `default_ttl`: none
    /// - `evict_workers`: 0 (synchronous lock-free eviction callbacks)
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

    /// Sets the number of 1-second slots in each shard's time wheel.
    ///
    /// Entries expiring beyond `wheel_size` seconds are stored in the overflow
    /// lazily-sorted buffer (pre-sorted off-lock during idle ticks). Default is `3600` (1 hour).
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

    /// Configures a bounded pool of `n` background worker threads to execute
    /// [`EvictCache`] expiration callbacks concurrently in batches (ignored by
    /// plain [`Cache`]). Default is `0`, which executes `on_evict` synchronously
    /// outside shard locks on the expiration thread.
    ///
    /// Enable this option when large batches of entries may expire simultaneously
    /// so callbacks do not stall the `<= 5ms` expiration scheduler.
    pub fn evict_workers(mut self, n: usize) -> Self {
        self.cfg.evict_workers = n;
        self
    }

    /// Builds and starts the [`Cache`] with its single adaptive background
    /// expiration thread (and optional eviction worker pool).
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

struct WakeState {
    stop: bool,
    woken: bool,
}

struct EvictQueueState<V> {
    batches: VecDeque<Vec<EvictedEntry<V>>>,
    closed: bool,
}

struct EvictPool<V> {
    cap: usize,
    state: Mutex<EvictQueueState<V>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<V> EvictPool<V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            state: Mutex::new(EvictQueueState {
                batches: VecDeque::with_capacity(cap.min(64)),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn send(&self, batch: Vec<EvictedEntry<V>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.batches.len() >= self.cap && !state.closed {
            state = self
                .not_full
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if state.closed {
            return;
        }
        state.batches.push_back(batch);
        self.not_empty.notify_one();
    }

    fn recv(&self) -> Option<Vec<EvictedEntry<V>>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(batch) = state.batches.pop_front() {
                self.not_full.notify_one();
                return Some(batch);
            }
            if state.closed {
                return None;
            }
            state = self
                .not_empty
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

pub(crate) struct CacheInner<K, V, P> {
    hasher: RandomState,
    pub(crate) shards: Box<[Shard<K, V, P>]>,
    mask: u64,
    pub(crate) clock: Clock,
    default_ttl: Option<Expiry>,
    policy: P,
    next_wakeup_ms: AtomicU64,
    evict_pool: Option<Arc<EvictPool<V>>>,
    closed: AtomicBool,
    wake_lock: Mutex<WakeState>,
    wake_cvar: Condvar,
}

/// A concurrent, sharded in-memory TTL cache and keyed delayed-task wheel.
///
/// Backed by per-shard `std::sync::RwLock`, a fixed 1-second time wheel paired
/// with a 5ms bitset sub-wheel (`<= 5ms` precision, zero in-lock sorting), and
/// an off-lock pre-sorted overflow buffer driven by a single background OS thread.
///
/// Plain `Cache<K, V>` uses [`NoEvict`] (zero-sized) and incurs zero eviction
/// hook overhead. For values that implement [`Evictable`](crate::Evictable) and
/// require cleanup callbacks, use [`EvictCache<K, V>`].
///
/// Dropping `Cache` automatically calls [`close`](Self::close) to stop
/// background threads and drain entries.
pub struct Cache<K, V, P = NoEvict>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    pub(crate) inner: Arc<CacheInner<K, V, P>>,
    close_once: Once,
    ticker_handle: Mutex<Option<JoinHandle<()>>>,
    worker_handles: Mutex<Vec<JoinHandle<()>>>,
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

        let mut worker_handles = Vec::new();
        let evict_pool = if P::ENABLED && cfg.evict_workers > 0 {
            let cap = (cfg.evict_workers * 4).max(64);
            let pool = Arc::new(EvictPool::new(cap));
            for i in 0..cfg.evict_workers {
                let worker_pool = Arc::clone(&pool);
                let worker_policy = policy.clone();
                let h = thread::Builder::new()
                    .name(format!("cachex-evict-{i}"))
                    .spawn(move || {
                        while let Some(batch) = worker_pool.recv() {
                            for item in batch {
                                worker_policy.on_evict(item.value, item.reason);
                            }
                        }
                    })
                    .expect("cachex: failed to spawn eviction worker thread");
                worker_handles.push(h);
            }
            Some(pool)
        } else {
            None
        };

        let inner = Arc::new(CacheInner {
            hasher: RandomState::new(),
            shards: shards.into_boxed_slice(),
            mask: (cfg.shards - 1) as u64,
            clock,
            default_ttl: cfg.default_ttl,
            policy,
            next_wakeup_ms: AtomicU64::new(0),
            evict_pool,
            closed: AtomicBool::new(false),
            wake_lock: Mutex::new(WakeState {
                stop: false,
                woken: false,
            }),
            wake_cvar: Condvar::new(),
        });

        let handle = if spawn_ticker {
            let bg = Arc::clone(&inner);
            let h = thread::Builder::new()
                .name("cachex-ticker".into())
                .spawn(move || tick_loop(bg))
                .expect("cachex: failed to spawn background ticker thread");
            Some(h)
        } else {
            None
        };

        Self {
            inner,
            close_once: Once::new(),
            ticker_handle: Mutex::new(handle),
            worker_handles: Mutex::new(worker_handles),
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
    fn notify_early(&self, fire_ms: NonZeroU64) {
        // SeqCst load pairs with `tick_loop`'s SeqCst store to `next_wakeup_ms`
        // (Dekker protocol) so no concurrent sub-second write can miss a wakeup.
        let next = self.inner.next_wakeup_ms.load(Ordering::SeqCst);
        if next > 0 && fire_ms.get() >= next {
            return;
        }
        let mut wake = self
            .inner
            .wake_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !wake.woken {
            wake.woken = true;
            self.inner.wake_cvar.notify_one();
        }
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
        if let Some(early) = shard.set(key, value, ttl.into()) {
            self.notify_early(early);
        }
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
        let (stored, early) = shard.set_nx(key, value, ttl.into());
        if let Some(fire) = early {
            self.notify_early(fire);
        }
        stored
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
        let (ok, early) = self.shard_for(key).touch(key, ttl.into());
        if let Some(fire) = early {
            self.notify_early(fire);
        }
        ok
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

    /// Stops the background expiration thread, waits for any in-flight eviction
    /// workers to complete, and clears all shards.
    ///
    /// On [`EvictCache`], remaining entries are drained and notified with
    /// [`EvictReason::Closed`] (or [`EvictReason::Expired`] if already past their TTL).
    /// Calling `close` more than once is safe and idempotent.
    pub fn close(&self) {
        self.close_once.call_once(|| {
            self.inner.closed.store(true, Ordering::Release);
            {
                let mut wake = self
                    .inner
                    .wake_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                wake.stop = true;
                self.inner.wake_cvar.notify_all();
            }
            if let Some(handle) = self
                .ticker_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = handle.join();
            }
            if let Some(pool) = &self.inner.evict_pool {
                pool.close();
            }
            let workers: Vec<JoinHandle<()>> = std::mem::take(
                &mut *self
                    .worker_handles
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            for h in workers {
                let _ = h.join();
            }
            for shard in self.inner.shards.iter() {
                shard.close();
            }
        });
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

fn dispatch_evicted<K, V, P>(inner: &CacheInner<K, V, P>, buf: &mut Vec<EvictedEntry<V>>)
where
    P: EvictPolicy<V>,
{
    if !P::ENABLED || buf.is_empty() {
        return;
    }
    if let Some(pool) = &inner.evict_pool {
        if buf.len() <= EVICT_WORKER_CHUNK_SIZE {
            pool.send(std::mem::take(buf));
        } else {
            while !buf.is_empty() {
                let chunk_len = buf.len().min(EVICT_WORKER_CHUNK_SIZE);
                let chunk: Vec<EvictedEntry<V>> = buf.drain(..chunk_len).collect();
                pool.send(chunk);
            }
        }
    } else {
        for item in buf.drain(..) {
            inner.policy.on_evict(item.value, item.reason);
        }
    }
    if buf.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
        *buf = Vec::new();
    }
}

/// Adaptive scheduling state shared between the live background ticker thread
/// and deterministic mock-clock unit tests.
pub(crate) struct AdaptiveScheduler {
    next_wheel_ms: u64,
}

impl AdaptiveScheduler {
    pub(crate) fn new(start_ms: NonZeroU64) -> Self {
        Self {
            next_wheel_ms: start_ms.get().saturating_add(FIXED_TICK_MS),
        }
    }

    /// Runs one adaptive tick at `now` and returns the next target wakeup timestamp (ms).
    /// Returns `None` if the cache was closed.
    pub(crate) fn step<K, V, P>(
        &mut self,
        inner: &CacheInner<K, V, P>,
        now: NonZeroU64,
        evict_buf: &mut Vec<EvictedEntry<V>>,
    ) -> Option<u64>
    where
        K: Eq + Hash + Clone,
        P: EvictPolicy<V>,
    {
        let now_ms = now.get();
        let wheel_due = now_ms >= self.next_wheel_ms;
        if wheel_due {
            let steps = (now_ms - self.next_wheel_ms) / FIXED_TICK_MS + 1;
            self.next_wheel_ms = self
                .next_wheel_ms
                .saturating_add(steps.saturating_mul(FIXED_TICK_MS));
        }

        let mut dispatch = |buf: &mut Vec<EvictedEntry<V>>| dispatch_evicted(inner, buf);

        let mut earliest = self.next_wheel_ms;
        for shard in inner.shards.iter() {
            if inner.closed.load(Ordering::Acquire) {
                return None;
            }
            if wheel_due {
                shard.on_wheel_tick(now, evict_buf, &mut dispatch);
            } else {
                let ne = shard.next_early_ms.load(Ordering::Acquire);
                if ne > 0 && ne <= now_ms {
                    shard.on_early_tick(now, evict_buf, &mut dispatch);
                }
            }
            let ne = shard.next_early_ms.load(Ordering::Acquire);
            if ne > 0 && ne < earliest {
                earliest = ne;
            }
        }

        // Clear any stale `woken` flag BEFORE publishing `next_wakeup_ms` and
        // running the Dekker re-scan so a concurrent writer firing afterwards
        // sets `woken = true` and is guaranteed never to be missed.
        {
            let mut wake = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            if wake.stop {
                return None;
            }
            wake.woken = false;
        }

        // Publish earliest wakeup target, then re-scan shards' `next_early_ms`
        // (Dekker SeqCst store-load ordering) so concurrent writes never miss a wakeup.
        inner.next_wakeup_ms.store(earliest, Ordering::SeqCst);
        for shard in inner.shards.iter() {
            let ne = shard.next_early_ms.load(Ordering::SeqCst);
            if ne > 0 && ne < earliest {
                earliest = ne;
                inner.next_wakeup_ms.store(earliest, Ordering::SeqCst);
            }
        }

        Some(earliest)
    }
}

fn tick_loop<K, V, P>(inner: Arc<CacheInner<K, V, P>>)
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    let mut scheduler = AdaptiveScheduler::new(inner.clock.now_ms());
    let mut evict_buf: Vec<EvictedEntry<V>> = Vec::new();

    loop {
        let now = inner.clock.now_ms();
        let Some(fire_ms) = scheduler.step(&inner, now, &mut evict_buf) else {
            return;
        };

        let delay_ms = fire_ms.saturating_sub(inner.clock.now_ms().get());
        if delay_ms == 0 {
            if inner.closed.load(Ordering::Acquire) {
                return;
            }
            continue;
        }

        let mut wake = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        if wake.stop {
            return;
        }
        if wake.woken {
            wake.woken = false;
            continue;
        }
        let (mut wake, _) = inner
            .wake_cvar
            .wait_timeout(wake, Duration::from_millis(delay_ms))
            .unwrap_or_else(|e| e.into_inner());
        if wake.stop {
            return;
        }
        wake.woken = false;
    }
}
