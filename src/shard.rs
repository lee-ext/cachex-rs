use std::borrow::Borrow;
use std::collections::HashMap;
use std::collections::hash_map::{self, OccupiedEntry};
use std::hash::Hash;
use std::num::NonZeroU64;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(test)]
use std::sync::Arc;

use crate::config::{Config, Expiry, FIXED_TICK_MS};
use crate::evict::{EvictReason, EvictedEntry, OnEvictFn};
use crate::wheel::{
    SLICE_COMPACT_MIN_LEN, ScheduleTier, SlotOutcome, TimeWheel, sort_expire_items_desc,
};

const EVICT_SAMPLE_SIZE: usize = 5;

/// Top two bits of `Entry::version` record whether the entry is currently
/// scheduled directly in a 1s wheel slot or a 5ms sub-wheel slot, allowing
/// same-bucket overwrites to reuse the version with zero zombie buildup.
const IN_WHEEL_FLAG: u64 = 1 << 63;
const IN_SUB_WHEEL_FLAG: u64 = 1 << 62;
const VERSION_FLAGS_MASK: u64 = IN_WHEEL_FLAG | IN_SUB_WHEEL_FLAG;

#[derive(Clone)]
pub(crate) enum Clock {
    Monotonic(Instant),
    #[cfg(test)]
    Mock(Arc<AtomicU64>),
}

impl Clock {
    pub(crate) fn monotonic() -> Self {
        Clock::Monotonic(Instant::now())
    }

    #[cfg(test)]
    pub(crate) fn mock() -> (Self, Arc<AtomicU64>) {
        let ms = Arc::new(AtomicU64::new(0));
        (Clock::Mock(Arc::clone(&ms)), ms)
    }

    /// Returns a monotonic millisecond timestamp guaranteed `>= 1`.
    #[inline]
    pub(crate) fn now_ms(&self) -> NonZeroU64 {
        let elapsed = match self {
            Clock::Monotonic(epoch) => epoch.elapsed().as_millis().min(u64::MAX as u128) as u64,
            #[cfg(test)]
            Clock::Mock(ms) => ms.load(Ordering::Acquire),
        };
        NonZeroU64::MIN.saturating_add(elapsed)
    }
}

#[inline]
fn duration_to_ms(d: Duration) -> u64 {
    let ms = d.as_millis();
    let rounded = if !d.subsec_nanos().is_multiple_of(1_000_000) {
        ms.saturating_add(1)
    } else {
        ms
    };
    rounded.min(u64::MAX as u128) as u64
}

#[inline]
fn add_duration(now: NonZeroU64, d: Duration) -> NonZeroU64 {
    now.saturating_add(duration_to_ms(d))
}

pub(crate) struct Entry<V> {
    pub(crate) value: V,
    /// Monotonic millisecond deadline (`None` means never expires).
    /// Niche-optimized to 8 bytes.
    pub(crate) expire_at: Option<NonZeroU64>,
    pub(crate) version: u64,
}

pub(crate) struct ShardState<K, V> {
    pub(crate) closed: bool,
    pub(crate) items: HashMap<K, Entry<V>>,
    pub(crate) wheel: TimeWheel<K>,
    pub(crate) version: u64,
}

/// A single cache shard, aligned to 128 bytes to prevent false sharing across
/// both 64-byte (x86-64) and 128-byte (Apple Silicon) cache lines.
#[repr(align(128))]
pub(crate) struct Shard<K, V> {
    pub(crate) state: RwLock<ShardState<K, V>>,
    /// True once any TTL entry has been scheduled since init/reset. Read
    /// lock-free by the 1s wheel ticker to skip write-locking `NO_TTL`-only shards.
    pub(crate) has_timed: AtomicBool,
    /// Earliest scheduled 5ms sub-slot fire timestamp (`0` if none).
    /// Updated under shard write lock and read lock-free by the adaptive ticker.
    pub(crate) next_early_ms: AtomicU64,
    clock: Clock,
    max_entries: usize,
    on_evict: Option<OnEvictFn<K, V>>,
}

impl<K, V> Shard<K, V>
where
    K: Eq + Hash + Clone,
{
    pub(crate) fn new(
        clock: Clock,
        cfg: &Config,
        max_entries: usize,
        on_evict: Option<OnEvictFn<K, V>>,
        start_ms: NonZeroU64,
    ) -> Self {
        Self {
            state: RwLock::new(ShardState {
                closed: false,
                items: HashMap::new(),
                wheel: TimeWheel::new(cfg.wheel_size, FIXED_TICK_MS, start_ms.get()),
                version: 0,
            }),
            has_timed: AtomicBool::new(false),
            next_early_ms: AtomicU64::new(0),
            clock,
            max_entries,
            on_evict,
        }
    }

    /// Updates `next_early_ms` when `early` strictly tightens this shard's
    /// earliest 5ms sub-wheel wakeup, returning `Some(fire)` only when
    /// `Cache::notify_early` needs to be called.
    #[inline]
    fn record_early_locked(&self, early: Option<NonZeroU64>) -> Option<NonZeroU64> {
        let fire = early?;
        let fire_ms = fire.get();
        let cur = self.next_early_ms.load(Ordering::Relaxed);
        if cur == 0 || fire_ms < cur {
            // SeqCst pairs with Cache::wakeup.next_wakeup_ms (Dekker protocol)
            // so concurrent sub-second writes never miss an early wakeup.
            self.next_early_ms.store(fire_ms, Ordering::SeqCst);
            return Some(fire);
        }
        None
    }

    /// Unconditionally stores `(key, value, ttl)` (or deletes `key` on
    /// `Duration::ZERO`) and invokes `notify(fire_ms)` immediately after
    /// releasing the shard write lock—before any old-value `on_evict` callback
    /// or `Drop`—when the entry strictly tightened this shard's earliest 5ms
    /// sub-wheel wakeup.
    #[inline]
    pub(crate) fn set(&self, key: K, value: V, ttl: Expiry, notify: impl FnOnce(NonZeroU64)) {
        if ttl.is_immediate_expire() {
            self.delete(&key);
            return;
        }
        self.set_inner::<false>(key, value, ttl, |_| true, notify);
    }

    /// Atomically evaluates `pred(existing_live_value)` under the shard write
    /// lock and stores `(key, value, ttl)` only if `pred` returns `true`.
    ///
    /// Lazily expired entries are presented to `pred` as `None` (and removed if
    /// `pred` returns `false`). Passing `Duration::ZERO` returns `false`
    /// without storing or deleting any existing entry.
    #[inline]
    pub(crate) fn set_if(
        &self,
        key: K,
        value: V,
        ttl: Expiry,
        pred: impl FnOnce(Option<&V>) -> bool,
        notify: impl FnOnce(NonZeroU64),
    ) -> bool {
        if ttl.is_immediate_expire() {
            return false;
        }
        self.set_inner::<true>(key, value, ttl, pred, notify)
    }

    fn set_inner<const CHECK_PRED: bool>(
        &self,
        key: K,
        value: V,
        ttl: Expiry,
        pred: impl FnOnce(Option<&V>) -> bool,
        notify: impl FnOnce(NonZeroU64),
    ) -> bool {
        let has_evict = self.on_evict.is_some();
        // Declared outside the lock guard so heavy `K`/`V` destructors always
        // run outside the shard write lock even when `on_evict` is not set.
        let mut evicted: Option<EvictedEntry<K, V>> = None;
        let mut _dropped_val: Option<V> = None;
        let mut _dropped_key: Option<K> = None;
        let mut notify_early: Option<NonZeroU64> = None;
        let stored;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return false;
            }
            // Read the monotonic clock lazily inside the write lock so lock-wait
            // time does not eat into short TTLs, while `NO_TTL` writes and
            // rejected `set_if` predicates skip clock reads whenever possible.
            let mut now: Option<NonZeroU64> = None;
            let at_capacity = self.max_entries > 0 && state.items.len() >= self.max_entries;
            let ShardState {
                items,
                wheel,
                version,
                ..
            } = &mut *state;

            let early;
            let need_compact;
            match items.entry(key) {
                hash_map::Entry::Occupied(mut occ) => {
                    let expired = (CHECK_PRED || has_evict)
                        && occ.get().expire_at.is_some_and(|exp| {
                            *now.get_or_insert_with(|| self.clock.now_ms()) >= exp
                        });
                    let should_store = if CHECK_PRED {
                        let live = if expired {
                            None
                        } else {
                            Some(&occ.get().value)
                        };
                        pred(live)
                    } else {
                        true
                    };
                    if !should_store {
                        if expired {
                            let (k, removed) = occ.remove_entry();
                            if has_evict {
                                evicted = Some(EvictedEntry {
                                    key: k,
                                    value: removed.value,
                                    reason: EvictReason::Expired,
                                });
                            } else {
                                _dropped_val = Some(removed.value);
                            }
                            maybe_compact_overflow_locked(&mut state);
                        }
                        stored = false;
                        early = None;
                        need_compact = false;
                    } else {
                        let (old_val, early_ms, added_overflow) = match ttl {
                            Expiry::Never => {
                                let e = occ.get_mut();
                                e.expire_at = None;
                                e.version = next_version(version, None);
                                (std::mem::replace(&mut e.value, value), None, false)
                            }
                            Expiry::After(d) => {
                                let ts = *now.get_or_insert_with(|| self.clock.now_ms());
                                replace_occupied_timed(
                                    wheel,
                                    &self.has_timed,
                                    version,
                                    &mut occ,
                                    value,
                                    d,
                                    ts,
                                )
                            }
                        };
                        if has_evict {
                            evicted = Some(EvictedEntry {
                                key: occ.key().clone(),
                                value: old_val,
                                reason: if expired {
                                    EvictReason::Expired
                                } else {
                                    EvictReason::Replaced
                                },
                            });
                        } else {
                            _dropped_val = Some(old_val);
                        }
                        stored = true;
                        early = early_ms;
                        need_compact = added_overflow;
                    }
                }
                hash_map::Entry::Vacant(vac) => {
                    if CHECK_PRED && !pred(None) {
                        _dropped_key = Some(vac.into_key());
                        return false;
                    }
                    if at_capacity {
                        let ts_for_evict = *now.get_or_insert_with(|| self.clock.now_ms());
                        let key = vac.into_key();
                        let victim = evict_one_locked(items, ts_for_evict);
                        let (entry, early_ms, added_overflow) =
                            schedule_new(wheel, &self.has_timed, version, &key, value, ttl, now);
                        items.insert(key, entry);
                        if has_evict {
                            evicted = Some(victim);
                        } else {
                            _dropped_val = Some(victim.value);
                        }
                        early = early_ms;
                        need_compact = added_overflow;
                    } else {
                        let ts_opt = match ttl {
                            Expiry::Never => None,
                            Expiry::After(_) => {
                                Some(*now.get_or_insert_with(|| self.clock.now_ms()))
                            }
                        };
                        let (entry, early_ms, added_overflow) = schedule_new(
                            wheel,
                            &self.has_timed,
                            version,
                            vac.key(),
                            value,
                            ttl,
                            ts_opt,
                        );
                        vac.insert(entry);
                        early = early_ms;
                        need_compact = added_overflow;
                    }
                    stored = true;
                }
            }
            if stored {
                notify_early = self.record_early_locked(early);
                if need_compact {
                    maybe_compact_overflow_locked(&mut state);
                }
            }
        }

        // Wake the scheduler before running any user `on_evict` callback or
        // dropping the old value so a slow or panicking callback/Drop cannot
        // delay or cancel the early wakeup already recorded in `next_early_ms`.
        if let Some(fire) = notify_early {
            notify(fire);
        }
        if let (Some(cb), Some(ev)) = (&self.on_evict, evicted) {
            cb(ev.key, ev.value, ev.reason);
        }
        stored
    }

    #[inline]
    pub(crate) fn touch<Q>(&self, key: &Q, ttl: Expiry) -> (bool, Option<NonZeroU64>)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.touch_if(key, ttl, |_| true)
    }

    pub(crate) fn touch_if<Q>(
        &self,
        key: &Q,
        ttl: Expiry,
        pred: impl FnOnce(&V) -> bool,
    ) -> (bool, Option<NonZeroU64>)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let mut evicted = None;
        let mut early: Option<NonZeroU64> = None;
        let updated;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return (false, None);
            }
            let ShardState {
                items,
                wheel,
                version,
                ..
            } = &mut *state;

            let Some(existing) = items.get_mut(key) else {
                return (false, None);
            };

            let mut now: Option<NonZeroU64> = None;
            let expired = existing
                .expire_at
                .is_some_and(|exp| *now.get_or_insert_with(|| self.clock.now_ms()) >= exp);

            if expired {
                let (k, removed) = items.remove_entry(key).expect("key verified present");
                evicted = Some(EvictedEntry {
                    key: k,
                    value: removed.value,
                    reason: EvictReason::Expired,
                });
                maybe_compact_overflow_locked(&mut state);
                updated = false;
            } else if !pred(&existing.value) {
                return (false, None);
            } else if ttl.is_immediate_expire() {
                let (k, removed) = items.remove_entry(key).expect("key verified present");
                evicted = Some(EvictedEntry {
                    key: k,
                    value: removed.value,
                    reason: EvictReason::Deleted,
                });
                maybe_compact_overflow_locked(&mut state);
                updated = true;
            } else {
                match ttl {
                    Expiry::Never => {
                        existing.expire_at = None;
                        existing.version = next_version(version, None);
                        return (true, None);
                    }
                    Expiry::After(d) => {
                        let ts = *now.get_or_insert_with(|| self.clock.now_ms());
                        let exp = add_duration(ts, d);
                        ensure_timed_locked(wheel, &self.has_timed, ts);

                        let (new_bucket, new_tier) = wheel.classify(exp.get());
                        if can_reuse_slot(
                            wheel,
                            existing.expire_at,
                            existing.version,
                            exp,
                            new_bucket,
                            new_tier,
                        ) {
                            existing.expire_at = Some(exp);
                        } else {
                            let new_ver = next_version(version, Some(new_tier));
                            existing.expire_at = Some(exp);
                            existing.version = new_ver;

                            let owned_key = items
                                .get_key_value(key)
                                .expect("key verified present")
                                .0
                                .clone();
                            let fire = wheel.add_classified(
                                owned_key,
                                new_ver,
                                exp.get(),
                                new_bucket,
                                new_tier,
                            );
                            early = self.record_early_locked(fire);
                            if new_tier == ScheduleTier::Overflow {
                                maybe_compact_overflow_locked(&mut state);
                            }
                        }
                    }
                }
                updated = true;
            }
        }

        if let (Some(cb), Some(ev)) = (&self.on_evict, evicted) {
            cb(ev.key, ev.value, ev.reason);
        }
        (updated, early)
    }

    pub(crate) fn get_mut_with<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let mut expired_entry = None;
        let out = {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return None;
            }
            let existing = state.items.get_mut(key)?;
            if existing
                .expire_at
                .is_some_and(|exp| self.clock.now_ms() >= exp)
            {
                let (k, removed) = state
                    .items
                    .remove_entry(key)
                    .expect("key verified present");
                expired_entry = Some(EvictedEntry {
                    key: k,
                    value: removed.value,
                    reason: EvictReason::Expired,
                });
                maybe_compact_overflow_locked(&mut state);
                None
            } else {
                Some(f(&mut existing.value))
            }
        };

        if let (Some(cb), Some(ev)) = (&self.on_evict, expired_entry) {
            cb(ev.key, ev.value, ev.reason);
        }
        out
    }

    pub(crate) fn get_with<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<(R, Expiry)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let e = state.items.get(key)?;
        if let Some(exp) = e.expire_at {
            let now = self.clock.now_ms();
            if now >= exp {
                // Lazy expiration without upgrading to a write lock;
                // the time wheel / sub-wheel removes the stale entry.
                return None;
            }
            let remaining = Duration::from_millis(exp.get() - now.get());
            return Some((f(&e.value), Expiry::After(remaining)));
        }
        Some((f(&e.value), Expiry::Never))
    }

    pub(crate) fn has<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Some(e) = state.items.get(key) else {
            return false;
        };
        e.expire_at.is_none_or(|exp| self.clock.now_ms() < exp)
    }

    // Classify deadline before overflow compaction so compaction latency cannot
    // push a live removal across its deadline; skip clock reads for plain `delete`.
    fn remove_entry<Q>(&self, key: &Q, classify_expired: bool) -> Option<EvictedEntry<K, V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return None;
        }
        let (key, entry) = state.items.remove_entry(key)?;
        let reason = if classify_expired
            && entry
                .expire_at
                .is_some_and(|exp| self.clock.now_ms() >= exp)
        {
            EvictReason::Expired
        } else {
            EvictReason::Deleted
        };
        maybe_compact_overflow_locked(&mut state);
        Some(EvictedEntry {
            key,
            value: entry.value,
            reason,
        })
    }

    pub(crate) fn take<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let entry = self.remove_entry(key, true)?;
        if entry.reason == EvictReason::Expired {
            if let Some(cb) = &self.on_evict {
                cb(entry.key, entry.value, entry.reason);
            }
            return None;
        }
        Some(entry.value)
    }

    pub(crate) fn delete<Q>(&self, key: &Q)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if let Some(entry) = self.remove_entry(key, self.on_evict.is_some())
            && let Some(cb) = &self.on_evict
        {
            cb(entry.key, entry.value, entry.reason);
        }
    }

    pub(crate) fn clear(&self, reason: EvictReason) {
        self.clear_and_close(reason, false);
    }

    pub(crate) fn close(&self) {
        self.clear_and_close(EvictReason::Closed, true);
    }

    fn clear_and_close(&self, reason: EvictReason, mark_closed: bool) {
        let has_evict = self.on_evict.is_some();
        let drained: Vec<EvictedEntry<K, V>>;
        let _dropped_items: HashMap<K, Entry<V>>;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let now = self.clock.now_ms();
            if mark_closed {
                state.closed = true;
            }
            if has_evict && !state.items.is_empty() {
                drained = state
                    .items
                    .drain()
                    .map(|(k, e)| {
                        let r = if e.expire_at.is_some_and(|exp| now >= exp) {
                            EvictReason::Expired
                        } else {
                            reason
                        };
                        EvictedEntry {
                            key: k,
                            value: e.value,
                            reason: r,
                        }
                    })
                    .collect();
                _dropped_items = HashMap::new();
            } else {
                // Move items out so `Drop` runs outside the shard write lock.
                _dropped_items = std::mem::take(&mut state.items);
                drained = Vec::new();
            }
            state.wheel.reset(now.get());
            self.has_timed.store(false, Ordering::Release);
            self.next_early_ms.store(0, Ordering::SeqCst);
        }

        if let Some(cb) = &self.on_evict {
            for item in drained {
                if mark_closed {
                    item.notify_isolated(cb);
                } else {
                    cb(item.key, item.value, item.reason);
                }
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        state.items.len()
    }

    pub(crate) fn snapshot(&self) -> Vec<(K, V)>
    where
        V: Clone,
    {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let now = self.clock.now_ms();
        let mut out = Vec::with_capacity(state.items.len());
        for (k, e) in &state.items {
            if e.expire_at.is_some_and(|exp| now >= exp) {
                continue;
            }
            out.push((k.clone(), e.value.clone()));
        }
        out
    }

    /// Advances the 1s wheel, drains due 5ms sub-slots, refreshes
    /// `next_early_ms`, and—on idle ticks—pre-sorts `overflow` completely
    /// outside the shard write lock.
    pub(crate) fn on_wheel_tick<D>(
        &self,
        now: NonZeroU64,
        buf: &mut Vec<EvictedEntry<K, V>>,
        dispatch: &mut D,
    ) where
        D: FnMut(&mut Vec<EvictedEntry<K, V>>),
    {
        let defer_drop = self.on_evict.is_some() || std::mem::needs_drop::<V>();
        let mut sort_job = None;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let ShardState { items, wheel, .. } = &mut *state;

            let did_work = wheel.advance(now.get(), |key, version, target_tier| {
                let Some(cur) = items.get_mut(key) else {
                    return SlotOutcome::Stale;
                };
                if cur.version != version {
                    return SlotOutcome::Stale;
                }
                let Some(exp) = cur.expire_at else {
                    return SlotOutcome::Stale;
                };
                if now >= exp {
                    let (k, removed) = items.remove_entry(key).expect("key verified present");
                    if defer_drop {
                        buf.push(EvictedEntry {
                            key: k,
                            value: removed.value,
                            reason: EvictReason::Expired,
                        });
                    }
                    SlotOutcome::Expired
                } else if let Some(tier) = target_tier {
                    let new_ver = with_tier_flag(cur.version, tier);
                    cur.version = new_ver;
                    SlotOutcome::Promote {
                        expire_at: exp.get(),
                        version: new_ver,
                    }
                } else {
                    SlotOutcome::Stale
                }
            });

            if wheel.should_pre_sort_overflow(did_work) {
                sort_job = Some(wheel.take_overflow_for_sort());
            }
            self.next_early_ms
                .store(wheel.next_sub_expire_ms(), Ordering::SeqCst);
        }

        if !buf.is_empty() {
            dispatch(buf);
        }

        // Off-lock overflow pre-sort: zero lock contention with concurrent get/set.
        if let Some((mut batch, epoch_gen)) = sort_job {
            sort_expire_items_desc(&mut batch);
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if !state.closed {
                state.wheel.return_sorted_overflow(batch, epoch_gen);
            }
        }
    }

    /// Drains due 5ms sub-slots (single `HashMap::entry` lookup per item) and
    /// refreshes `next_early_ms`.
    pub(crate) fn on_early_tick<D>(
        &self,
        now: NonZeroU64,
        buf: &mut Vec<EvictedEntry<K, V>>,
        dispatch: &mut D,
    ) where
        D: FnMut(&mut Vec<EvictedEntry<K, V>>),
    {
        let defer_drop = self.on_evict.is_some() || std::mem::needs_drop::<V>();

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let ShardState { items, wheel, .. } = &mut *state;

            wheel.expire_sub(now.get(), |key, version| {
                if let hash_map::Entry::Occupied(occ) = items.entry(key) {
                    let cur = occ.get();
                    if cur.version == version && cur.expire_at.is_some_and(|exp| now >= exp) {
                        let (k, removed) = occ.remove_entry();
                        if defer_drop {
                            buf.push(EvictedEntry {
                                key: k,
                                value: removed.value,
                                reason: EvictReason::Expired,
                            });
                        }
                        return true;
                    }
                }
                false
            });

            self.next_early_ms
                .store(wheel.next_sub_expire_ms(), Ordering::SeqCst);
        }

        if !buf.is_empty() {
            dispatch(buf);
        }
    }
}

#[inline]
fn ensure_timed_locked<K>(wheel: &mut TimeWheel<K>, has_timed: &AtomicBool, now: NonZeroU64) {
    if !has_timed.load(Ordering::Relaxed) {
        wheel.sync_tick(now.get());
        has_timed.store(true, Ordering::Release);
    }
}

#[inline]
fn with_tier_flag(version: u64, tier: ScheduleTier) -> u64 {
    let flags = match tier {
        ScheduleTier::Wheel => IN_WHEEL_FLAG,
        ScheduleTier::Sub => IN_SUB_WHEEL_FLAG,
        ScheduleTier::Overflow => 0,
    };
    (version & !VERSION_FLAGS_MASK) | flags
}

#[inline]
fn next_version(counter: &mut u64, tier: Option<ScheduleTier>) -> u64 {
    *counter = counter.wrapping_add(1);
    match tier {
        Some(t) => with_tier_flag(*counter, t),
        None => *counter & !VERSION_FLAGS_MASK,
    }
}

fn replace_occupied_timed<K, V>(
    wheel: &mut TimeWheel<K>,
    has_timed: &AtomicBool,
    version_counter: &mut u64,
    occ: &mut OccupiedEntry<'_, K, Entry<V>>,
    value: V,
    ttl: Duration,
    now: NonZeroU64,
) -> (V, Option<NonZeroU64>, bool)
where
    K: Clone,
{
    let exp = add_duration(now, ttl);
    let old_expire_at = occ.get().expire_at;
    let old_version = occ.get().version;

    ensure_timed_locked(wheel, has_timed, now);

    let (new_bucket, new_tier) = wheel.classify(exp.get());
    if can_reuse_slot(wheel, old_expire_at, old_version, exp, new_bucket, new_tier) {
        let e = occ.get_mut();
        let old_val = std::mem::replace(&mut e.value, value);
        e.expire_at = Some(exp);
        return (old_val, None, false);
    }

    let new_ver = next_version(version_counter, Some(new_tier));
    let early = wheel.add_classified(occ.key().clone(), new_ver, exp.get(), new_bucket, new_tier);
    let e = occ.get_mut();
    let old_val = std::mem::replace(&mut e.value, value);
    e.expire_at = Some(exp);
    e.version = new_ver;
    (old_val, early, new_tier == ScheduleTier::Overflow)
}

fn schedule_new<K, V>(
    wheel: &mut TimeWheel<K>,
    has_timed: &AtomicBool,
    version_counter: &mut u64,
    key: &K,
    value: V,
    ttl: Expiry,
    now: Option<NonZeroU64>,
) -> (Entry<V>, Option<NonZeroU64>, bool)
where
    K: Clone,
{
    let (version, expire_at, early, added_overflow) = match ttl {
        Expiry::Never => (next_version(version_counter, None), None, None, false),
        Expiry::After(d) => {
            let ts = now.expect("finite TTL requires a timestamp");
            let exp = add_duration(ts, d);
            ensure_timed_locked(wheel, has_timed, ts);
            let (bucket, tier) = wheel.classify(exp.get());
            let version = next_version(version_counter, Some(tier));
            let early = wheel.add_classified(key.clone(), version, exp.get(), bucket, tier);
            (version, Some(exp), early, tier == ScheduleTier::Overflow)
        }
    };
    (
        Entry {
            value,
            expire_at,
            version,
        },
        early,
        added_overflow,
    )
}

#[inline]
fn can_reuse_slot<K>(
    wheel: &TimeWheel<K>,
    old_expire_at: Option<NonZeroU64>,
    old_version: u64,
    new_exp: NonZeroU64,
    new_bucket: u64,
    new_tier: ScheduleTier,
) -> bool {
    let Some(old_exp) = old_expire_at else {
        return false;
    };
    match new_tier {
        ScheduleTier::Wheel if (old_version & IN_WHEEL_FLAG) != 0 => {
            let (old_bucket, old_tier) = wheel.classify(old_exp.get());
            old_tier == ScheduleTier::Wheel
                && old_bucket == new_bucket
                && old_bucket > wheel.current_tick
        }
        ScheduleTier::Sub if (old_version & IN_SUB_WHEEL_FLAG) != 0 => {
            let (_, old_tier) = wheel.classify(old_exp.get());
            if old_tier == ScheduleTier::Sub {
                let old_sub = wheel.sub_index(old_exp.get());
                let new_sub = wheel.sub_index(new_exp.get());
                old_sub == new_sub && wheel.has_sub_bit(old_sub)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn maybe_compact_overflow_locked<K, V>(state: &mut ShardState<K, V>)
where
    K: Eq + Hash,
{
    let ShardState { items, wheel, .. } = state;
    if wheel.overflow.len() > SLICE_COMPACT_MIN_LEN && wheel.overflow.len() > 2 * items.len() {
        wheel.compact_overflow(|key, version| {
            items.get(key).is_some_and(|cur| cur.version == version)
        });
    }
}

/// Evicts one entry from a non-empty shard map by sampling the first five
/// entries in map iteration order (expired first, then earliest-expiring, then
/// oldest version), transferring ownership of both `K` and `V`.
fn evict_one_locked<K, V>(items: &mut HashMap<K, Entry<V>>, now: NonZeroU64) -> EvictedEntry<K, V>
where
    K: Eq + Hash + Clone,
{
    let mut victim = None;
    let mut reason = EvictReason::Capacity;
    for (key, entry) in items.iter().take(EVICT_SAMPLE_SIZE) {
        if entry.expire_at.is_some_and(|exp| now >= exp) {
            victim = Some((key, entry));
            reason = EvictReason::Expired;
            break;
        }
        if victim.is_none_or(|(_, current)| is_better_victim(entry, current)) {
            victim = Some((key, entry));
        }
    }

    let (key, _) = victim.expect("evict_one_locked called on non-empty map");
    let key = key.clone();
    let removed = items.remove(&key).expect("sampled victim present");
    EvictedEntry {
        key,
        value: removed.value,
        reason,
    }
}

#[inline]
fn is_better_victim<V>(candidate: &Entry<V>, current: &Entry<V>) -> bool {
    match (candidate.expire_at, current.expire_at) {
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(c), Some(r)) if c != r => c < r,
        _ => (candidate.version & !VERSION_FLAGS_MASK) < (current.version & !VERSION_FLAGS_MASK),
    }
}
