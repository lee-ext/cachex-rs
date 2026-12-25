use std::borrow::Borrow;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash, RandomState};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::config::{Config, EVICT_WORKER_CHUNK_SIZE, Expiry, FIXED_TICK_MS};
use crate::evict::{EvictReason, EvictedEntry, OnEvictFn};
use crate::shard::{Clock, Shard};
use crate::wheel::SLOT_SHRINK_CAP_THRESHOLD;

/// Builder for configuring and constructing a [`Cache`].
pub struct CacheBuilder<K, V> {
    cfg: Config,
    on_evict: Option<OnEvictFn<K, V>>,
}

impl<K, V> Default for CacheBuilder<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> CacheBuilder<K, V> {
    /// Creates a new builder with default settings:
    /// - `shards`: 32
    /// - `wheel_size`: 3600 (1 hour at fixed 1s tick, paired with a 5ms bitset sub-wheel)
    /// - `max_entries`: 0 (unbounded)
    /// - `default_ttl`: none
    /// - `on_evict`: none
    /// - `evict_workers`: 0 (synchronous lock-free eviction callbacks)
    pub fn new() -> Self {
        Self {
            cfg: Config::default(),
            on_evict: None,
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
    /// Each shard gets `ceil(n / shards)` entries. A full shard inspects the
    /// first five entries in map iteration order, preferring expired entries,
    /// then earliest-expiring, then oldest version. `0` disables the limit (default).
    pub fn max_entries(mut self, n: usize) -> Self {
        self.cfg.max_entries = n;
        self
    }

    /// Sets the default TTL used by [`Cache::set`], [`Cache::set_if`],
    /// [`Cache::touch`], and [`Cache::touch_if`] when called directly on
    /// [`Cache`] rather than through [`Cache::with_ttl`].
    ///
    /// Pass a positive [`Duration`] or [`Expiry::Never`] / [`NO_TTL`](crate::NO_TTL).
    /// Passing `Duration::ZERO` panics in [`build`](Self::build).
    pub fn default_ttl(mut self, ttl: impl Into<Expiry>) -> Self {
        self.cfg.default_ttl = Some(ttl.into());
        self
    }

    /// Registers an eviction callback invoked with owned `(key, value, reason)`
    /// **outside** shard locks (safe to re-enter `Cache`, except never call
    /// [`Cache::close`] on the same cache from inside `on_evict`) at most once
    /// per stored entry on expiration, capacity eviction, deletion, replacement,
    /// or `close()` / `Drop`.
    ///
    /// Use [`Cache::take`] to atomically remove and reclaim ownership of a live
    /// entry without triggering `on_evict`.
    ///
    /// Timer callbacks run on the expiration thread or the optional
    /// [`evict_workers`](Self::evict_workers) pool; mutations and shutdown run
    /// on the calling thread. Under unwinding builds, timer and shutdown
    /// callbacks isolate panics per entry so one failing callback cannot halt
    /// expiration or shutdown; panics from ordinary mutations propagate to the
    /// caller. With `panic = "abort"`, any panic terminates the process.
    ///
    /// # Warning
    /// Keep callbacks short—do **not** perform synchronous slow or blocking
    /// operations (network I/O, RPC calls, database writes, disk flushes)
    /// inside `on_evict`, as they will stall callers or delay the expiration
    /// scheduler. Offload slow work to an async channel / worker thread, or
    /// configure [`evict_workers`](Self::evict_workers) for burst expirations.
    pub fn on_evict<F>(mut self, f: F) -> Self
    where
        F: Fn(K, V, EvictReason) + Send + Sync + 'static,
    {
        self.on_evict = Some(Arc::new(f));
        self
    }

    /// Configures a bounded pool of `n` background worker threads to execute
    /// expiration `on_evict` callbacks concurrently in batches (ignored if
    /// [`on_evict`](Self::on_evict) is not set). Default is `0`, which executes
    /// `on_evict` synchronously outside shard locks on the expiration thread.
    ///
    /// A full worker queue backpressures the expiration thread until a worker
    /// accepts another batch, and callbacks may complete out of order.
    pub fn evict_workers(mut self, n: usize) -> Self {
        self.cfg.evict_workers = n;
        self
    }

    /// Builds and starts the [`Cache`] with its single adaptive background
    /// expiration thread (and optional eviction worker pool).
    pub fn build(self) -> Cache<K, V>
    where
        K: Eq + Hash + Clone + Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        Cache::from_parts(self.cfg, self.on_evict, Clock::monotonic(), true)
    }

    #[cfg(test)]
    pub(crate) fn build_with_mock_clock(self, clock: Clock) -> Cache<K, V>
    where
        K: Eq + Hash + Clone + Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        Cache::from_parts(self.cfg, self.on_evict, clock, false)
    }
}

pub(crate) struct WakeFlags {
    stop: bool,
    woken: bool,
}

/// Mutated scheduler wakeup state aligned to 128 bytes so it never shares a
/// 64B (x86-64) or 128B (Apple Silicon) cache line with read-only hot fields
/// in [`CacheInner`].
#[repr(align(128))]
pub(crate) struct WakeupState {
    next_wakeup_ms: AtomicU64,
    wake_lock: Mutex<WakeFlags>,
    wake_cvar: Condvar,
}

struct EvictQueueState<K, V> {
    batches: VecDeque<Vec<EvictedEntry<K, V>>>,
    closed: bool,
}

struct EvictPool<K, V> {
    cap: usize,
    state: Mutex<EvictQueueState<K, V>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<K, V> EvictPool<K, V> {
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

    fn send(&self, batch: Vec<EvictedEntry<K, V>>) {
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

    fn recv(&self) -> Option<Vec<EvictedEntry<K, V>>> {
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

pub(crate) struct CacheInner<K, V> {
    // Read-only (or write-once) hot fields accessed by every get/set.
    pub(crate) hasher: RandomState,
    pub(crate) shards: Box<[Shard<K, V>]>,
    pub(crate) mask: u64,
    pub(crate) closed: AtomicBool,
    default_ttl: Option<Expiry>,
    pub(crate) clock: Clock,
    on_evict: Option<OnEvictFn<K, V>>,
    evict_pool: Option<Arc<EvictPool<K, V>>>,

    // Isolated on its own 128B cache line(s) from hot read-only fields above.
    pub(crate) wakeup: WakeupState,
}

/// A concurrent, sharded in-memory TTL cache and keyed delayed-task wheel.
///
/// Backed by per-shard `std::sync::RwLock`, a fixed 1-second time wheel paired
/// with a 5ms bitset sub-wheel (zero in-lock sorting; actual callback latency
/// depends on OS scheduling, lock contention, and callback load), and an
/// off-lock pre-sorted overflow buffer driven by a single background OS thread.
///
/// Configure [`CacheBuilder::on_evict`] to handle evicted entries (or run keyed
/// delayed tasks with `Cache<K, ()>` or `Cache<K, Payload>`). Dropping `Cache`
/// automatically calls [`close`](Self::close) to stop background threads and
/// drain entries.
pub struct Cache<K, V>
where
    K: Eq + Hash + Clone,
{
    pub(crate) inner: Arc<CacheInner<K, V>>,
    close_once: Once,
    ticker_handle: Mutex<Option<JoinHandle<()>>>,
    worker_handles: Mutex<Vec<JoinHandle<()>>>,
}

impl<K, V> Default for Cache<K, V>
where
    K: Eq + Hash + Clone + Send + Sync + 'static,
    V: Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> Cache<K, V>
where
    K: Eq + Hash + Clone,
{
    /// Creates a new [`CacheBuilder`] to configure the cache.
    pub fn builder() -> CacheBuilder<K, V> {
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

    fn from_parts(
        cfg: Config,
        on_evict: Option<OnEvictFn<K, V>>,
        clock: Clock,
        spawn_ticker: bool,
    ) -> Self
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

        // Capture a single phase origin shared by all shards and the ticker loop
        // so 1s wheel buckets remain phase-locked across init, sync_tick, and reset.
        let start_ms = clock.now_ms();
        let mut shards = Vec::with_capacity(cfg.shards);
        for _ in 0..cfg.shards {
            shards.push(Shard::new(
                clock.clone(),
                &cfg,
                max_per_shard,
                on_evict.clone(),
                start_ms,
            ));
        }

        let mut worker_handles = Vec::new();
        let evict_pool = if let Some(cb) = &on_evict
            && cfg.evict_workers > 0
        {
            let cap = (cfg.evict_workers * 4).max(64);
            let pool = Arc::new(EvictPool::new(cap));
            for i in 0..cfg.evict_workers {
                let worker_pool = Arc::clone(&pool);
                let worker_cb = Arc::clone(cb);
                let h = thread::Builder::new()
                    .name(format!("cachex-evict-{i}"))
                    .spawn(move || {
                        while let Some(batch) = worker_pool.recv() {
                            for item in batch {
                                item.notify_isolated(&worker_cb);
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
            closed: AtomicBool::new(false),
            default_ttl: cfg.default_ttl,
            clock,
            on_evict,
            evict_pool,
            wakeup: WakeupState {
                next_wakeup_ms: AtomicU64::new(0),
                wake_lock: Mutex::new(WakeFlags {
                    stop: false,
                    woken: false,
                }),
                wake_cvar: Condvar::new(),
            },
        });

        let handle = if spawn_ticker {
            let bg = Arc::clone(&inner);
            let h = thread::Builder::new()
                .name("cachex-ticker".into())
                .spawn(move || tick_loop(bg, start_ms))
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
    fn shard_for<Q>(&self, key: &Q) -> &Shard<K, V>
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
        let next = self.inner.wakeup.next_wakeup_ms.load(Ordering::SeqCst);
        if next > 0 && fire_ms.get() >= next {
            return;
        }
        let mut wake = self
            .inner
            .wakeup
            .wake_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !wake.woken {
            wake.woken = true;
            self.inner.wakeup.wake_cvar.notify_one();
        }
    }

    #[inline]
    fn require_default_ttl(&self) -> Expiry {
        self.inner.default_ttl.expect(
            "cachex: default TTL not configured; use CacheBuilder::default_ttl or Cache::with_ttl",
        )
    }

    /// Returns a lightweight, zero-allocation [`TtlScope`] bound to an explicit
    /// `ttl` for subsequent `set`, `set_if`, `touch`, and `touch_if` calls.
    ///
    /// Pass a positive [`Duration`], [`Expiry::Never`] / [`NO_TTL`](crate::NO_TTL),
    /// or `Duration::ZERO` (immediate expiration). The returned scope is `Copy`
    /// and can be reused across repeated calls sharing the same TTL.
    #[inline]
    pub fn with_ttl(&self, ttl: impl Into<Expiry>) -> TtlScope<'_, K, V> {
        TtlScope {
            cache: self,
            ttl: ttl.into(),
        }
    }

    /// Stores `key` with `value` using the cache's default TTL.
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn set(&self, key: K, value: V) {
        let ttl = self.require_default_ttl();
        self.with_ttl(ttl).set(key, value);
    }

    /// Atomically evaluates `pred(existing_live_value)` under the shard write
    /// lock and stores `key` with `value` using the default TTL only if `pred`
    /// returns `true`. Returns `true` if stored.
    ///
    /// Absent or lazily expired entries are passed to `pred` as `None`.
    /// For example, insert-if-absent (`set_nx`) is `cache.set_if(k, v, |cur| cur.is_none())`.
    ///
    /// Keep `pred` short and do **not** call any method on the same `Cache`
    /// inside `pred` (to avoid write-lock deadlock).
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn set_if(&self, key: K, value: V, pred: impl FnOnce(Option<&V>) -> bool) -> bool {
        let ttl = self.require_default_ttl();
        self.with_ttl(ttl).set_if(key, value, pred)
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
        self.with_ttl(ttl).touch(key)
    }

    /// Atomically evaluates `pred(&value)` for an existing live `key` under the
    /// shard write lock and renews its expiration using the default TTL only if
    /// `pred` returns `true`. Returns `true` if the key was updated.
    ///
    /// Absent or lazily expired keys return `false` without calling `pred`.
    /// Keep `pred` short and do **not** call any method on the same `Cache`
    /// inside `pred` (to avoid write-lock deadlock).
    ///
    /// # Panics
    /// Panics if [`CacheBuilder::default_ttl`] was not configured.
    pub fn touch_if<Q>(&self, key: &Q, pred: impl FnOnce(&V) -> bool) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let ttl = self.require_default_ttl();
        self.with_ttl(ttl).touch_if(key, pred)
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

    /// Modifies the value for a live `key` in-place under an exclusive shard
    /// write lock without cloning `V`, replacing ownership, changing TTL, or
    /// triggering `EvictReason::Replaced`.
    ///
    /// Returns `None` without calling `f` if `key` is absent, lazily expired
    /// (which removes the expired entry and fires `EvictReason::Expired` outside
    /// the shard lock), or closed.
    ///
    /// # Warning
    /// Keep `f` short and pure in-memory, and **never** call any method on the
    /// same `Cache` inside `f` (to avoid write-lock deadlock).
    pub fn get_mut_with<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        self.shard_for(key).get_mut_with(key, f)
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
    /// `on_evict`, transferring ownership back to the caller.
    ///
    /// If `key` is absent or already expired, returns `None` (and notifies
    /// `EvictReason::Expired` if `on_evict` is configured and a lazily expired
    /// entry was removed).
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
    /// time. Reads hide expired entries immediately, though they may still
    /// count toward `len()` until the time wheel or a mutation removes them.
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
    pub fn iter(&self) -> CacheIter<'_, K, V>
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
    /// If `on_evict` is configured, remaining entries are drained and notified
    /// with [`EvictReason::Closed`] (or [`EvictReason::Expired`] if already past
    /// their TTL). Calling `close` more than once is safe and idempotent.
    pub fn close(&self) {
        self.close_once.call_once(|| {
            self.inner.closed.store(true, Ordering::Release);
            {
                let mut wake = self
                    .inner
                    .wakeup
                    .wake_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                wake.stop = true;
                self.inner.wakeup.wake_cvar.notify_all();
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

impl<K, V> Drop for Cache<K, V>
where
    K: Eq + Hash + Clone,
{
    fn drop(&mut self) {
        self.close();
    }
}

/// Lightweight, zero-allocation view of a [`Cache`] bound to an explicit
/// [`Expiry`], created via [`Cache::with_ttl`].
///
/// Implements `Copy` regardless of `K`/`V` bounds so a single scope can be
/// reused across repeated calls sharing the same TTL.
pub struct TtlScope<'a, K, V>
where
    K: Eq + Hash + Clone,
{
    cache: &'a Cache<K, V>,
    ttl: Expiry,
}

impl<K, V> Clone for TtlScope<'_, K, V>
where
    K: Eq + Hash + Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<K, V> Copy for TtlScope<'_, K, V> where K: Eq + Hash + Clone {}

impl<K, V> TtlScope<'_, K, V>
where
    K: Eq + Hash + Clone,
{
    /// Stores `key` with `value` using this scope's TTL.
    ///
    /// Passing `Duration::ZERO` treats the entry as immediately expired: it is
    /// not stored and any existing entry for `key` is deleted.
    #[inline]
    pub fn set(&self, key: K, value: V) {
        if self.cache.inner.closed.load(Ordering::Acquire) {
            return;
        }
        let shard = self.cache.shard_for(&key);
        shard.set(key, value, self.ttl, |early| self.cache.notify_early(early));
    }

    /// Atomically evaluates `pred(existing_live_value)` under the shard write
    /// lock and stores `key` with `value` using this scope's TTL only if `pred`
    /// returns `true`. Returns `true` if stored.
    ///
    /// Absent or lazily expired entries are passed to `pred` as `None`.
    /// Passing `Duration::ZERO` treats the entry as immediately expired and
    /// does not store or delete anything (returns `false`).
    ///
    /// Keep `pred` short and do **not** call any method on the same `Cache`
    /// inside `pred` (to avoid write-lock deadlock).
    #[inline]
    pub fn set_if(&self, key: K, value: V, pred: impl FnOnce(Option<&V>) -> bool) -> bool {
        if self.cache.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        let shard = self.cache.shard_for(&key);
        shard.set_if(key, value, self.ttl, pred, |fire| {
            self.cache.notify_early(fire)
        })
    }

    /// Updates the TTL of an existing live `key` to this scope's TTL without
    /// replacing its value. Returns `true` if the key existed.
    ///
    /// Pass [`NO_TTL`](crate::NO_TTL) to remove expiration, or `Duration::ZERO`
    /// to expire (delete) the key immediately.
    #[inline]
    pub fn touch<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.cache.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        let (ok, early) = self.cache.shard_for(key).touch(key, self.ttl);
        if let Some(fire) = early {
            self.cache.notify_early(fire);
        }
        ok
    }

    /// Atomically evaluates `pred(&value)` for an existing live `key` under the
    /// shard write lock and updates its TTL to this scope's TTL only if `pred`
    /// returns `true`. Returns `true` if the key was updated.
    ///
    /// Passing `Duration::ZERO` atomically deletes `key` if it is live and
    /// satisfies `pred`. Absent or lazily expired keys return `false` without
    /// calling `pred`.
    ///
    /// Keep `pred` short and do **not** call any method on the same `Cache`
    /// inside `pred` (to avoid write-lock deadlock).
    #[inline]
    pub fn touch_if<Q>(&self, key: &Q, pred: impl FnOnce(&V) -> bool) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.cache.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        let (ok, early) = self.cache.shard_for(key).touch_if(key, self.ttl, pred);
        if let Some(fire) = early {
            self.cache.notify_early(fire);
        }
        ok
    }
}

/// Iterator over live key-value pairs returned by [`Cache::iter`].
pub struct CacheIter<'a, K, V>
where
    K: Eq + Hash + Clone,
{
    cache: &'a Cache<K, V>,
    shard_idx: usize,
    current: std::vec::IntoIter<(K, V)>,
}

impl<'a, K, V> Iterator for CacheIter<'a, K, V>
where
    K: Eq + Hash + Clone,
    V: Clone,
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

fn dispatch_evicted<K, V>(inner: &CacheInner<K, V>, buf: &mut Vec<EvictedEntry<K, V>>) {
    if buf.is_empty() {
        return;
    }
    match (&inner.on_evict, &inner.evict_pool) {
        (None, _) => buf.clear(),
        (Some(_), Some(pool)) if buf.len() <= EVICT_WORKER_CHUNK_SIZE => {
            pool.send(std::mem::take(buf));
        }
        (Some(_), Some(pool)) => {
            let mut items = buf.drain(..);
            while items.len() > 0 {
                pool.send(items.by_ref().take(EVICT_WORKER_CHUNK_SIZE).collect());
            }
        }
        (Some(cb), None) => {
            for item in buf.drain(..) {
                item.notify_isolated(cb);
            }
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
    pub(crate) fn step<K, V>(
        &mut self,
        inner: &CacheInner<K, V>,
        now: NonZeroU64,
        evict_buf: &mut Vec<EvictedEntry<K, V>>,
    ) -> Option<u64>
    where
        K: Eq + Hash + Clone,
    {
        let now_ms = now.get();
        let wheel_due = now_ms >= self.next_wheel_ms;
        if wheel_due {
            let steps = (now_ms - self.next_wheel_ms) / FIXED_TICK_MS + 1;
            self.next_wheel_ms = self
                .next_wheel_ms
                .saturating_add(steps.saturating_mul(FIXED_TICK_MS));
        }

        let mut dispatch = |buf: &mut Vec<EvictedEntry<K, V>>| dispatch_evicted(inner, buf);

        let mut earliest = self.next_wheel_ms;
        for shard in inner.shards.iter() {
            if inner.closed.load(Ordering::Acquire) {
                return None;
            }
            if wheel_due {
                if shard.has_timed.load(Ordering::Acquire) {
                    shard.on_wheel_tick(now, evict_buf, &mut dispatch);
                }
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
            let mut wake = inner
                .wakeup
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if wake.stop {
                return None;
            }
            wake.woken = false;
        }

        // Publish earliest wakeup target, then re-scan shards' `next_early_ms`
        // (Dekker SeqCst store-load ordering) so concurrent writes never miss a wakeup.
        inner
            .wakeup
            .next_wakeup_ms
            .store(earliest, Ordering::SeqCst);
        for shard in inner.shards.iter() {
            let ne = shard.next_early_ms.load(Ordering::SeqCst);
            if ne > 0 && ne < earliest {
                earliest = ne;
                inner
                    .wakeup
                    .next_wakeup_ms
                    .store(earliest, Ordering::SeqCst);
            }
        }

        Some(earliest)
    }
}

fn tick_loop<K, V>(inner: Arc<CacheInner<K, V>>, start_ms: NonZeroU64)
where
    K: Eq + Hash + Clone,
{
    let mut scheduler = AdaptiveScheduler::new(start_ms);
    let mut evict_buf: Vec<EvictedEntry<K, V>> = Vec::new();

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

        let mut wake = inner
            .wakeup
            .wake_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if wake.stop {
            return;
        }
        if wake.woken {
            wake.woken = false;
            continue;
        }
        let (mut wake, _) = inner
            .wakeup
            .wake_cvar
            .wait_timeout(wake, Duration::from_millis(delay_ms))
            .unwrap_or_else(|e| e.into_inner());
        if wake.stop {
            return;
        }
        wake.woken = false;
    }
}
