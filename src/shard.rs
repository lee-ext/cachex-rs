use std::borrow::Borrow;
use std::collections::HashMap;
use std::collections::hash_map::{self, OccupiedEntry};
use std::hash::Hash;
use std::num::NonZeroU64;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(test)]
use std::sync::Arc;

use crate::config::{Config, Expiry, FIXED_TICK_MS};
use crate::evict::{EvictPolicy, EvictReason, EvictedEntry, NoEvict};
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
fn add_ttl(now: NonZeroU64, ttl: Expiry) -> Option<NonZeroU64> {
    match ttl {
        Expiry::Never => None,
        Expiry::After(d) => Some(now.saturating_add(duration_to_ms(d))),
    }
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
pub(crate) struct Shard<K, V, P = NoEvict> {
    pub(crate) state: RwLock<ShardState<K, V>>,
    /// Earliest scheduled 5ms sub-slot fire timestamp (`0` if none).
    /// Updated under shard write lock and read lock-free by the adaptive ticker.
    pub(crate) next_early_ms: AtomicU64,
    clock: Clock,
    max_entries: usize,
    policy: P,
}

impl<K, V, P> Shard<K, V, P>
where
    K: Eq + Hash + Clone,
    P: EvictPolicy<V>,
{
    pub(crate) fn new(clock: Clock, cfg: &Config, max_entries: usize, policy: P) -> Self {
        let now = clock.now_ms();
        Self {
            state: RwLock::new(ShardState {
                closed: false,
                items: HashMap::new(),
                wheel: TimeWheel::new(cfg.wheel_size, FIXED_TICK_MS, now.get()),
                version: 0,
            }),
            next_early_ms: AtomicU64::new(0),
            clock,
            max_entries,
            policy,
        }
    }

    #[inline]
    fn record_early_locked(&self, early: Option<NonZeroU64>) -> Option<NonZeroU64> {
        if let Some(fire) = early {
            let fire_ms = fire.get();
            let cur = self.next_early_ms.load(Ordering::Relaxed);
            if cur == 0 || fire_ms < cur {
                // SeqCst pairs with Cache::next_wakeup_ms (Dekker protocol) so
                // concurrent sub-second writes never miss an early wakeup.
                self.next_early_ms.store(fire_ms, Ordering::SeqCst);
            }
        }
        early
    }

    /// Stores `(key, value, ttl)` and returns `Some(fire_ms)` if the entry
    /// was placed in the 5ms sub-wheel and may require an early wakeup.
    pub(crate) fn set(&self, key: K, value: V, ttl: Expiry) -> Option<NonZeroU64> {
        if ttl.is_immediate_expire() {
            self.delete(&key);
            return None;
        }
        let now = self.clock.now_ms();
        let evicted: Option<(V, EvictReason)>;
        let early: Option<NonZeroU64>;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return None;
            }
            let at_capacity = self.max_entries > 0 && state.items.len() >= self.max_entries;
            let ShardState {
                items,
                wheel,
                version,
                ..
            } = &mut *state;

            let need_compact;
            (evicted, early, need_compact) = match items.entry(key) {
                hash_map::Entry::Occupied(mut occ) => {
                    let (old_val, reason, early_ms, added_overflow) =
                        replace_occupied(wheel, version, &mut occ, value, ttl, now);
                    (Some((old_val, reason)), early_ms, added_overflow)
                }
                hash_map::Entry::Vacant(vac) => {
                    if at_capacity {
                        let key = vac.into_key();
                        let victim = evict_one_locked(items, now);
                        let (entry, early_ms, added_overflow) =
                            schedule_new(wheel, version, &key, value, ttl, now);
                        items.insert(key, entry);
                        (Some(victim), early_ms, added_overflow)
                    } else {
                        let (entry, early_ms, added_overflow) =
                            schedule_new(wheel, version, vac.key(), value, ttl, now);
                        vac.insert(entry);
                        (None, early_ms, added_overflow)
                    }
                }
            };
            self.record_early_locked(early);
            if need_compact {
                maybe_compact_overflow_locked(&mut state);
            }
        }

        if P::ENABLED
            && let Some((v, reason)) = evicted
        {
            self.policy.on_evict(v, reason);
        }
        early
    }

    pub(crate) fn set_nx(&self, key: K, value: V, ttl: Expiry) -> (bool, Option<NonZeroU64>) {
        if ttl.is_immediate_expire() {
            return (false, None);
        }
        let now = self.clock.now_ms();
        let evicted: Option<(V, EvictReason)>;
        let early: Option<NonZeroU64>;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return (false, None);
            }
            let at_capacity = self.max_entries > 0 && state.items.len() >= self.max_entries;
            let ShardState {
                items,
                wheel,
                version,
                ..
            } = &mut *state;

            let need_compact;
            (evicted, early, need_compact) = match items.entry(key) {
                hash_map::Entry::Occupied(mut occ) => {
                    if occ.get().expire_at.is_none_or(|exp| now < exp) {
                        return (false, None);
                    }
                    let (old_val, reason, early_ms, added_overflow) =
                        replace_occupied(wheel, version, &mut occ, value, ttl, now);
                    (Some((old_val, reason)), early_ms, added_overflow)
                }
                hash_map::Entry::Vacant(vac) => {
                    if at_capacity {
                        let key = vac.into_key();
                        let victim = evict_one_locked(items, now);
                        let (entry, early_ms, added_overflow) =
                            schedule_new(wheel, version, &key, value, ttl, now);
                        items.insert(key, entry);
                        (Some(victim), early_ms, added_overflow)
                    } else {
                        let (entry, early_ms, added_overflow) =
                            schedule_new(wheel, version, vac.key(), value, ttl, now);
                        vac.insert(entry);
                        (None, early_ms, added_overflow)
                    }
                }
            };
            self.record_early_locked(early);
            if need_compact {
                maybe_compact_overflow_locked(&mut state);
            }
        }

        if P::ENABLED
            && let Some((v, reason)) = evicted
        {
            self.policy.on_evict(v, reason);
        }
        (true, early)
    }

    pub(crate) fn touch<Q>(&self, key: &Q, ttl: Expiry) -> (bool, Option<NonZeroU64>)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let now = self.clock.now_ms();
        let mut evicted: Option<(V, EvictReason)> = None;
        let mut early: Option<NonZeroU64> = None;
        let existed_live;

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

            if existing.expire_at.is_some_and(|exp| now >= exp) {
                let removed = items.remove(key).expect("key verified present");
                evicted = Some((removed.value, EvictReason::Expired));
                existed_live = false;
            } else if ttl.is_immediate_expire() {
                let removed = items.remove(key).expect("key verified present");
                evicted = Some((removed.value, EvictReason::Deleted));
                maybe_compact_overflow_locked(&mut state);
                existed_live = true;
            } else {
                let expire_at = add_ttl(now, ttl);
                let Some(exp) = expire_at else {
                    *version = version.wrapping_add(1);
                    existing.expire_at = None;
                    existing.version = *version & !VERSION_FLAGS_MASK;
                    return (true, None);
                };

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
                    *version = version.wrapping_add(1);
                    let mut new_ver = *version & !VERSION_FLAGS_MASK;
                    match new_tier {
                        ScheduleTier::Wheel => new_ver |= IN_WHEEL_FLAG,
                        ScheduleTier::Sub => new_ver |= IN_SUB_WHEEL_FLAG,
                        ScheduleTier::Overflow => {}
                    }
                    existing.expire_at = Some(exp);
                    existing.version = new_ver;

                    let owned_key = items
                        .get_key_value(key)
                        .expect("key verified present")
                        .0
                        .clone();
                    let fire =
                        wheel.add_classified(owned_key, new_ver, exp.get(), new_bucket, new_tier);
                    early = self.record_early_locked(fire);
                    if new_tier == ScheduleTier::Overflow {
                        maybe_compact_overflow_locked(&mut state);
                    }
                }
                existed_live = true;
            }
        }

        if P::ENABLED
            && let Some((v, reason)) = evicted
        {
            self.policy.on_evict(v, reason);
        }
        (existed_live, early)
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

    pub(crate) fn take<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let existing = {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return None;
            }
            let removed = state.items.remove(key)?;
            maybe_compact_overflow_locked(&mut state);
            removed
        };

        if existing.expire_at.is_some_and(|exp| self.clock.now_ms() >= exp) {
            if P::ENABLED {
                self.policy.on_evict(existing.value, EvictReason::Expired);
            }
            return None;
        }
        Some(existing.value)
    }

    pub(crate) fn delete<Q>(&self, key: &Q)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let removed = {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let removed = state.items.remove(key);
            if removed.is_some() {
                maybe_compact_overflow_locked(&mut state);
            }
            removed
        };

        if P::ENABLED
            && let Some(existing) = removed
        {
            let reason = if existing.expire_at.is_some_and(|exp| self.clock.now_ms() >= exp) {
                EvictReason::Expired
            } else {
                EvictReason::Deleted
            };
            self.policy.on_evict(existing.value, reason);
        }
    }

    pub(crate) fn clear(&self, reason: EvictReason) {
        self.clear_and_close(reason, false);
    }

    pub(crate) fn close(&self) {
        self.clear_and_close(EvictReason::Closed, true);
    }

    fn clear_and_close(&self, reason: EvictReason, mark_closed: bool) {
        let now = self.clock.now_ms();
        let drained: Vec<EvictedEntry<V>>;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            if mark_closed {
                state.closed = true;
            }
            if P::ENABLED && !state.items.is_empty() {
                drained = state
                    .items
                    .drain()
                    .map(|(_, e)| {
                        let r = if e.expire_at.is_some_and(|exp| now >= exp) {
                            EvictReason::Expired
                        } else {
                            reason
                        };
                        EvictedEntry {
                            value: e.value,
                            reason: r,
                        }
                    })
                    .collect();
            } else {
                state.items.clear();
                drained = Vec::new();
            }
            state.wheel.reset(now.get());
            self.next_early_ms.store(0, Ordering::SeqCst);
        }

        if P::ENABLED {
            for item in drained {
                self.policy.on_evict(item.value, item.reason);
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
        let now = self.clock.now_ms();
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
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
        buf: &mut Vec<EvictedEntry<V>>,
        dispatch: &mut D,
    ) where
        D: FnMut(&mut Vec<EvictedEntry<V>>),
    {
        let mut sort_job = None;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let ShardState { items, wheel, .. } = &mut *state;

            let did_work = wheel.advance(now.get(), |key, version| {
                let Some(cur) = items.get(key) else {
                    return SlotOutcome::Stale;
                };
                if cur.version != version {
                    return SlotOutcome::Stale;
                }
                let Some(exp) = cur.expire_at else {
                    return SlotOutcome::Stale;
                };
                if now >= exp {
                    let removed = items.remove(key).expect("key verified present");
                    if P::ENABLED {
                        buf.push(EvictedEntry {
                            value: removed.value,
                            reason: EvictReason::Expired,
                        });
                    }
                    SlotOutcome::Expired
                } else {
                    SlotOutcome::Promote(exp.get())
                }
            });

            if !did_work && wheel.should_pre_sort_overflow() {
                sort_job = Some(wheel.take_overflow_for_sort());
            }
            self.next_early_ms
                .store(wheel.next_sub_expire_ms(), Ordering::SeqCst);
        }

        if P::ENABLED && !buf.is_empty() {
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

    /// Drains due 5ms sub-slots and refreshes `next_early_ms`.
    pub(crate) fn on_early_tick<D>(
        &self,
        now: NonZeroU64,
        buf: &mut Vec<EvictedEntry<V>>,
        dispatch: &mut D,
    ) where
        D: FnMut(&mut Vec<EvictedEntry<V>>),
    {
        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let ShardState { items, wheel, .. } = &mut *state;

            wheel.expire_sub(now.get(), |key, version| {
                let Some(cur) = items.get(key) else {
                    return SlotOutcome::Stale;
                };
                if cur.version != version {
                    return SlotOutcome::Stale;
                }
                if cur.expire_at.is_some_and(|exp| now >= exp) {
                    let removed = items.remove(key).expect("key verified present");
                    if P::ENABLED {
                        buf.push(EvictedEntry {
                            value: removed.value,
                            reason: EvictReason::Expired,
                        });
                    }
                    SlotOutcome::Expired
                } else {
                    SlotOutcome::Stale
                }
            });

            self.next_early_ms
                .store(wheel.next_sub_expire_ms(), Ordering::SeqCst);
        }

        if P::ENABLED && !buf.is_empty() {
            dispatch(buf);
        }
    }
}

fn replace_occupied<K, V>(
    wheel: &mut TimeWheel<K>,
    version_counter: &mut u64,
    occ: &mut OccupiedEntry<'_, K, Entry<V>>,
    value: V,
    ttl: Expiry,
    now: NonZeroU64,
) -> (V, EvictReason, Option<NonZeroU64>, bool)
where
    K: Clone,
{
    let expire_at = add_ttl(now, ttl);
    let old_expire_at = occ.get().expire_at;
    let old_version = occ.get().version;

    let reason = if old_expire_at.is_some_and(|exp| now >= exp) {
        EvictReason::Expired
    } else {
        EvictReason::Replaced
    };

    let Some(exp) = expire_at else {
        *version_counter = version_counter.wrapping_add(1);
        let new_ver = *version_counter & !VERSION_FLAGS_MASK;
        let e = occ.get_mut();
        let old_val = std::mem::replace(&mut e.value, value);
        e.expire_at = None;
        e.version = new_ver;
        return (old_val, reason, None, false);
    };

    let (new_bucket, new_tier) = wheel.classify(exp.get());
    if can_reuse_slot(wheel, old_expire_at, old_version, exp, new_bucket, new_tier) {
        let e = occ.get_mut();
        let old_val = std::mem::replace(&mut e.value, value);
        e.expire_at = Some(exp);
        return (old_val, reason, None, false);
    }

    *version_counter = version_counter.wrapping_add(1);
    let mut new_ver = *version_counter & !VERSION_FLAGS_MASK;
    match new_tier {
        ScheduleTier::Wheel => new_ver |= IN_WHEEL_FLAG,
        ScheduleTier::Sub => new_ver |= IN_SUB_WHEEL_FLAG,
        ScheduleTier::Overflow => {}
    }

    let early = wheel.add_classified(occ.key().clone(), new_ver, exp.get(), new_bucket, new_tier);
    let e = occ.get_mut();
    let old_val = std::mem::replace(&mut e.value, value);
    e.expire_at = Some(exp);
    e.version = new_ver;
    (old_val, reason, early, new_tier == ScheduleTier::Overflow)
}

fn schedule_new<K, V>(
    wheel: &mut TimeWheel<K>,
    version_counter: &mut u64,
    key: &K,
    value: V,
    ttl: Expiry,
    now: NonZeroU64,
) -> (Entry<V>, Option<NonZeroU64>, bool)
where
    K: Clone,
{
    let expire_at = add_ttl(now, ttl);
    *version_counter = version_counter.wrapping_add(1);
    let mut new_ver = *version_counter & !VERSION_FLAGS_MASK;
    let (early, added_overflow) = if let Some(exp) = expire_at {
        let (bucket, tier) = wheel.classify(exp.get());
        match tier {
            ScheduleTier::Wheel => new_ver |= IN_WHEEL_FLAG,
            ScheduleTier::Sub => new_ver |= IN_SUB_WHEEL_FLAG,
            ScheduleTier::Overflow => {}
        }
        let early = wheel.add_classified(key.clone(), new_ver, exp.get(), bucket, tier);
        (early, tier == ScheduleTier::Overflow)
    } else {
        (None, false)
    };
    (
        Entry {
            value,
            expire_at,
            version: new_ver,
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

/// Evicts one entry from a non-empty shard map using 5-key sampling
/// (expired first, then earliest-expiring, then oldest).
fn evict_one_locked<K, V>(items: &mut HashMap<K, Entry<V>>, now: NonZeroU64) -> (V, EvictReason)
where
    K: Eq + Hash + Clone,
{
    debug_assert!(!items.is_empty());

    let mut victim: Option<(K, Option<NonZeroU64>, u64)> = None;
    for (sampled, (k, e)) in items.iter().enumerate() {
        if e.expire_at.is_some_and(|exp| now >= exp) {
            let expired_key = k.clone();
            let removed = items
                .remove(&expired_key)
                .expect("sampled expired key present");
            return (removed.value, EvictReason::Expired);
        }
        let better = match &victim {
            None => true,
            Some((_, cur_exp, cur_ver)) => {
                is_better_victim((e.expire_at, e.version), (*cur_exp, *cur_ver))
            }
        };
        if better {
            victim = Some((k.clone(), e.expire_at, e.version));
        }
        if sampled + 1 >= EVICT_SAMPLE_SIZE {
            break;
        }
    }

    let (victim_key, _, _) = victim.expect("evict_one_locked called on non-empty map");
    let removed = items.remove(&victim_key).expect("sampled victim present");
    (removed.value, EvictReason::Capacity)
}

#[inline]
fn is_better_victim(cand: (Option<NonZeroU64>, u64), cur: (Option<NonZeroU64>, u64)) -> bool {
    let (cand_exp, cand_ver) = cand;
    let (cur_exp, cur_ver) = cur;
    match (cand_exp, cur_exp) {
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(c), Some(r)) if c != r => c < r,
        _ => (cand_ver & !VERSION_FLAGS_MASK) < (cur_ver & !VERSION_FLAGS_MASK),
    }
}
