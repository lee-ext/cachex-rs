use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::RwLock;
use std::time::{Duration, Instant};

#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{Config, Expiry};
use crate::evict::{EvictHook, EvictReason, EvictedEntry};
use crate::wheel::{OVERFLOW_COMPACT_MIN_LEN, SLOT_SHRINK_CAP_THRESHOLD, TimeWheel};

const EVICT_SAMPLE_SIZE: usize = 5;

/// Stored in the top bit of `Entry::version` when the entry's expiration is
/// scheduled directly in a time-wheel slot (not in overflow).
const IN_WHEEL_FLAG: u64 = 1 << 63;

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
        let ns = Arc::new(AtomicU64::new(0));
        (Clock::Mock(Arc::clone(&ns)), ns)
    }

    /// Returns a monotonic nanosecond timestamp >= 1, reserving 0 for "no expiration".
    #[inline]
    pub(crate) fn now_ns(&self) -> u64 {
        match self {
            Clock::Monotonic(epoch) => {
                let elapsed = epoch.elapsed().as_nanos();
                elapsed.min((u64::MAX - 1) as u128) as u64 + 1
            }
            #[cfg(test)]
            Clock::Mock(ns) => ns.load(Ordering::Acquire).saturating_add(1),
        }
    }
}

#[inline]
fn add_ttl(now: u64, ttl: Expiry) -> u64 {
    match ttl {
        Expiry::Never => 0,
        Expiry::After(d) => {
            let ns = d.as_nanos().min(u64::MAX as u128) as u64;
            now.saturating_add(ns)
        }
    }
}

pub(crate) struct Entry<V> {
    pub(crate) value: V,
    /// Monotonic nanosecond offset from epoch (`>= 1`); `0` means no expiration.
    pub(crate) expire_at: u64,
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
    clock: Clock,
    max_entries: usize,
    evict_hook: EvictHook<V>,
}

impl<K, V> Shard<K, V>
where
    K: Eq + Hash + Clone,
{
    pub(crate) fn new(
        clock: Clock,
        cfg: &Config,
        max_entries: usize,
        evict_hook: EvictHook<V>,
    ) -> Self {
        let tick_ns = cfg.tick_interval.as_nanos().min(u64::MAX as u128) as u64;
        let now = clock.now_ns();
        Self {
            state: RwLock::new(ShardState {
                closed: false,
                items: HashMap::new(),
                wheel: TimeWheel::new(cfg.wheel_size, tick_ns, now),
                version: 0,
            }),
            clock,
            max_entries,
            evict_hook,
        }
    }

    pub(crate) fn set(&self, key: K, value: V, ttl: Expiry) {
        if ttl.is_immediate_expire() {
            self.delete(&key);
            return;
        }
        let now = self.clock.now_ns();
        let mut evicted: Option<(V, EvictReason)> = None;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            if state.items.contains_key(&key) {
                let old_val = self.replace_existing_locked(&mut state, &key, value, ttl, now);
                if let Some((v, reason)) = old_val {
                    evicted = Some((v, reason));
                }
            } else {
                if self.max_entries > 0 && state.items.len() >= self.max_entries {
                    evicted = evict_one_locked(&mut state.items, now);
                }
                insert_new_locked(&mut state, key, value, ttl, now);
            }
        }

        if let Some((v, reason)) = evicted {
            self.evict_hook.notify(v, reason);
        }
    }

    pub(crate) fn set_nx(&self, key: K, value: V, ttl: Expiry) -> bool {
        if ttl.is_immediate_expire() {
            return false;
        }
        let now = self.clock.now_ns();
        let mut evicted: Option<(V, EvictReason)> = None;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return false;
            }
            if let Some(existing) = state.items.get(&key) {
                if existing.expire_at == 0 || now < existing.expire_at {
                    return false;
                }
                let old_val = self.replace_existing_locked(&mut state, &key, value, ttl, now);
                if let Some((v, reason)) = old_val {
                    evicted = Some((v, reason));
                }
            } else {
                if self.max_entries > 0 && state.items.len() >= self.max_entries {
                    evicted = evict_one_locked(&mut state.items, now);
                }
                insert_new_locked(&mut state, key, value, ttl, now);
            }
        }

        if let Some((v, reason)) = evicted {
            self.evict_hook.notify(v, reason);
        }
        true
    }

    pub(crate) fn touch<Q>(&self, key: &Q, ttl: Expiry) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let now = self.clock.now_ns();
        let mut evicted: Option<(V, EvictReason)> = None;
        let existed_live;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return false;
            }
            let Some(existing) = state.items.get(key) else {
                return false;
            };
            if existing.expire_at > 0 && now >= existing.expire_at {
                if let Some(removed) = state.items.remove(key) {
                    evicted = Some((removed.value, EvictReason::Expired));
                }
                existed_live = false;
            } else if ttl.is_immediate_expire() {
                if let Some(removed) = state.items.remove(key) {
                    evicted = Some((removed.value, EvictReason::Deleted));
                }
                maybe_compact_overflow_locked(&mut state);
                existed_live = true;
            } else {
                let expire_at = add_ttl(now, ttl);
                let old_expire_at = existing.expire_at;
                let old_version = existing.version;

                if can_reuse_wheel_slot(&state.wheel, old_expire_at, old_version, expire_at) {
                    if let Some(e) = state.items.get_mut(key) {
                        e.expire_at = expire_at;
                    }
                } else {
                    let owned_key = if expire_at > 0 {
                        state.items.get_key_value(key).map(|(k, _)| k.clone())
                    } else {
                        None
                    };
                    state.version = state.version.wrapping_add(1);
                    let mut version = state.version & !IN_WHEEL_FLAG;
                    if expire_at > 0 {
                        let (_, in_wheel) = state.wheel.scheduled_tick(expire_at);
                        if in_wheel {
                            version |= IN_WHEEL_FLAG;
                        }
                        if let Some(k) = owned_key {
                            state.wheel.add(k, version, expire_at);
                        }
                        maybe_compact_overflow_locked(&mut state);
                    }
                    if let Some(e) = state.items.get_mut(key) {
                        e.expire_at = expire_at;
                        e.version = version;
                    }
                }
                existed_live = true;
            }
        }

        if let Some((v, reason)) = evicted {
            self.evict_hook.notify(v, reason);
        }
        existed_live
    }

    fn replace_existing_locked(
        &self,
        state: &mut ShardState<K, V>,
        key: &K,
        value: V,
        ttl: Expiry,
        now: u64,
    ) -> Option<(V, EvictReason)> {
        let expire_at = add_ttl(now, ttl);
        let (old_expire_at, old_version) = {
            let e = state.items.get(key)?;
            (e.expire_at, e.version)
        };

        let reason = if old_expire_at > 0 && now >= old_expire_at {
            EvictReason::Expired
        } else {
            EvictReason::Replaced
        };

        if can_reuse_wheel_slot(&state.wheel, old_expire_at, old_version, expire_at) {
            let e = state.items.get_mut(key)?;
            let old_val = std::mem::replace(&mut e.value, value);
            e.expire_at = expire_at;
            return Some((old_val, reason));
        }

        state.version = state.version.wrapping_add(1);
        let mut version = state.version & !IN_WHEEL_FLAG;
        if expire_at > 0 {
            let (_, in_wheel) = state.wheel.scheduled_tick(expire_at);
            if in_wheel {
                version |= IN_WHEEL_FLAG;
            }
            state.wheel.add(key.clone(), version, expire_at);
            maybe_compact_overflow_locked(state);
        }

        let e = state.items.get_mut(key)?;
        let old_val = std::mem::replace(&mut e.value, value);
        e.expire_at = expire_at;
        e.version = version;
        Some((old_val, reason))
    }

    pub(crate) fn get_with<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<(R, Expiry)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let e = state.items.get(key)?;
        if e.expire_at > 0 {
            let now = self.clock.now_ns();
            if now >= e.expire_at {
                // Lazy expiration without upgrading to a write lock;
                // the time wheel (or next write) removes the stale entry.
                return None;
            }
            let remaining = Duration::from_nanos(e.expire_at - now);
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
        if e.expire_at > 0 {
            let now = self.clock.now_ns();
            if now >= e.expire_at {
                return false;
            }
        }
        true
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

        if existing.expire_at > 0 && self.clock.now_ns() >= existing.expire_at {
            self.evict_hook.notify(existing.value, EvictReason::Expired);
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

        if let Some(existing) = removed
            && self.evict_hook.is_enabled()
        {
            let reason = if existing.expire_at > 0 && self.clock.now_ns() >= existing.expire_at {
                EvictReason::Expired
            } else {
                EvictReason::Deleted
            };
            self.evict_hook.notify(existing.value, reason);
        }
    }

    pub(crate) fn clear(&self, reason: EvictReason) {
        self.clear_and_close(reason, false);
    }

    pub(crate) fn close(&self) {
        self.clear_and_close(EvictReason::Closed, true);
    }

    fn clear_and_close(&self, reason: EvictReason, mark_closed: bool) {
        let now = self.clock.now_ns();
        let drained: Vec<EvictedEntry<V>>;

        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            if mark_closed {
                state.closed = true;
            }
            if self.evict_hook.is_enabled() && !state.items.is_empty() {
                drained = state
                    .items
                    .drain()
                    .map(|(_, e)| {
                        let r = if e.expire_at > 0 && now >= e.expire_at {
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
            state.wheel.reset(now);
        }

        for item in drained {
            self.evict_hook.notify(item.value, item.reason);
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
        let now = self.clock.now_ns();
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(state.items.len());
        for (k, e) in &state.items {
            if e.expire_at > 0 && now >= e.expire_at {
                continue;
            }
            out.push((k.clone(), e.value.clone()));
        }
        out
    }

    pub(crate) fn on_tick(&self, now: u64, buf: &mut Vec<EvictedEntry<V>>) {
        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let ShardState { items, wheel, .. } = &mut *state;
            let has_hook = self.evict_hook.is_enabled();
            wheel.advance(now, |key, version| {
                let expired = matches!(
                    items.get(&key),
                    Some(cur) if cur.version == version && cur.expire_at > 0 && now >= cur.expire_at
                );
                if expired
                    && let Some(removed) = items.remove(&key)
                    && has_hook
                {
                    buf.push(EvictedEntry {
                        value: removed.value,
                        reason: EvictReason::Expired,
                    });
                }
            });
        }

        if !buf.is_empty() {
            for item in buf.drain(..) {
                self.evict_hook.notify(item.value, item.reason);
            }
            if buf.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
                *buf = Vec::new();
            }
        }
    }
}

#[inline]
fn can_reuse_wheel_slot<K>(
    wheel: &TimeWheel<K>,
    old_expire_at: u64,
    old_version: u64,
    new_expire_at: u64,
) -> bool {
    if new_expire_at == 0 || old_expire_at == 0 || (old_version & IN_WHEEL_FLAG) == 0 {
        return false;
    }
    let (old_tick, old_in_wheel) = wheel.scheduled_tick(old_expire_at);
    let (new_tick, new_in_wheel) = wheel.scheduled_tick(new_expire_at);
    old_in_wheel && new_in_wheel && old_tick == new_tick && old_tick > wheel.current_tick
}

fn insert_new_locked<K, V>(
    state: &mut ShardState<K, V>,
    key: K,
    value: V,
    ttl: Expiry,
    now: u64,
) where
    K: Eq + Hash + Clone,
{
    let expire_at = add_ttl(now, ttl);
    state.version = state.version.wrapping_add(1);
    let mut version = state.version & !IN_WHEEL_FLAG;
    if expire_at > 0 {
        let (_, in_wheel) = state.wheel.scheduled_tick(expire_at);
        if in_wheel {
            version |= IN_WHEEL_FLAG;
        }
        state.wheel.add(key.clone(), version, expire_at);
        maybe_compact_overflow_locked(state);
    }
    state.items.insert(
        key,
        Entry {
            value,
            expire_at,
            version,
        },
    );
}

fn maybe_compact_overflow_locked<K, V>(state: &mut ShardState<K, V>)
where
    K: Eq + Hash,
{
    let ShardState { items, wheel, .. } = state;
    if wheel.overflow.len() > OVERFLOW_COMPACT_MIN_LEN && wheel.overflow.len() > 2 * items.len() {
        wheel.compact_overflow(|key, version| {
            items.get(key).is_some_and(|cur| cur.version == version)
        });
    }
}

fn evict_one_locked<K, V>(items: &mut HashMap<K, Entry<V>>, now: u64) -> Option<(V, EvictReason)>
where
    K: Eq + Hash + Clone,
{
    let mut expired_key: Option<K> = None;
    let mut victim_key: Option<K> = None;
    let mut victim_meta: (u64, u64) = (0, 0);

    for (sampled, (k, e)) in items.iter().enumerate() {
        if e.expire_at > 0 && now >= e.expire_at {
            expired_key = Some(k.clone());
            break;
        }
        let cand_meta = (e.expire_at, e.version);
        if victim_key.is_none() || is_better_victim(cand_meta, victim_meta) {
            victim_key = Some(k.clone());
            victim_meta = cand_meta;
        }
        if sampled + 1 >= EVICT_SAMPLE_SIZE {
            break;
        }
    }

    if let Some(k) = expired_key {
        return items.remove(&k).map(|e| (e.value, EvictReason::Expired));
    }
    if let Some(k) = victim_key {
        return items.remove(&k).map(|e| (e.value, EvictReason::Capacity));
    }
    None
}

#[inline]
fn is_better_victim(cand: (u64, u64), cur: (u64, u64)) -> bool {
    let (cand_exp, cand_ver) = cand;
    let (cur_exp, cur_ver) = cur;
    match (cand_exp > 0, cur_exp > 0) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => {
            if cand_exp != cur_exp {
                cand_exp < cur_exp
            } else {
                (cand_ver & !IN_WHEEL_FLAG) < (cur_ver & !IN_WHEEL_FLAG)
            }
        }
        (false, false) => (cand_ver & !IN_WHEEL_FLAG) < (cur_ver & !IN_WHEEL_FLAG),
    }
}
