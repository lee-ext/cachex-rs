use std::cmp::Reverse;
use std::num::NonZeroU64;

use crate::config::{SUB_TICK_MS, SUB_WHEEL_SLOTS};

pub(crate) const SLOT_SHRINK_CAP_THRESHOLD: usize = 4096;
pub(crate) const SLICE_COMPACT_MIN_LEN: usize = 64;
const PRE_SORT_WINDOW_TICKS: u64 = 10; // pre-sort overflow during idle ticks near revolution
const PRE_SORT_COOLDOWN_TICKS: u64 = 30; // minimum ticks between idle overflow pre-sorts

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScheduleTier {
    Sub,
    Wheel,
    Overflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotOutcome {
    /// Entry was already removed, overwritten (stale version), or never expires.
    Stale,
    /// Entry had `now >= expire_at` and was removed.
    Expired,
    /// Entry is still live (`expire_at > now`) and should promote into the
    /// requested target tier using the updated `version` (with refreshed tier flag).
    Promote { expire_at: u64, version: u64 },
}

pub(crate) struct WheelItem<K> {
    pub(crate) key: K,
    pub(crate) version: u64,
}

pub(crate) struct ExpireItem<K> {
    pub(crate) key: K,
    pub(crate) version: u64,
    pub(crate) expire_at: u64,
}

/// 3-tier time wheel for a single shard with zero in-lock sorting on the
/// sub-second and 1s hot paths:
/// 1. `sub_slots`: lazily allocated 201 × 5ms sub-wheel slots covering `[0..1000ms]`
///    with a 256-bit occupancy bitset (`[u64; 4]`) for O(1) insert and O(1)
///    `trailing_zeros` next-wakeup lookup (`<= 5ms` precision, zero sorting).
/// 2. `slots`: lazily allocated fixed 1s floor-indexed wheel slots for
///    medium-term TTLs (up to `wheel_size` seconds). On slot drain, live
///    entries with remaining sub-second TTL promote directly into `sub_slots`
///    in O(1).
/// 3. `overflow`: entries beyond one wheel revolution (lazily sorted descending
///    by `expire_at`; detached and pre-sorted completely outside the shard lock
///    during idle ticks).
pub(crate) struct TimeWheel<K> {
    /// Lazily allocated on first `ScheduleTier::Wheel` insert (or overflow
    /// promotion) so `NO_TTL`-only, sub-second-only, and idle shards incur zero
    /// 1s wheel slot memory overhead.
    pub(crate) slots: Box<[Vec<WheelItem<K>>]>,
    pub(crate) wheel_size: usize,
    /// Lazily allocated on first sub-second entry so caches using only `NO_TTL`
    /// or whole-second TTLs incur zero sub-wheel memory overhead.
    pub(crate) sub_slots: Box<[Vec<WheelItem<K>>]>,
    pub(crate) sub_mask: [u64; 4],
    pub(crate) tick_ms: u64,
    pub(crate) start_ms: u64,
    pub(crate) current_tick: u64,
    pub(crate) overflow: Vec<ExpireItem<K>>,
    pub(crate) overflow_sorted: bool,
    pub(crate) last_overflow_sort_tick: u64,
    /// Incremented on `reset` to invalidate any in-flight off-lock overflow sort.
    pub(crate) epoch_gen: u64,
}

impl<K> TimeWheel<K> {
    pub(crate) fn new(wheel_size: usize, tick_ms: u64, start_ms: u64) -> Self {
        Self {
            slots: Box::default(),
            wheel_size: wheel_size.max(1),
            sub_slots: Box::default(),
            sub_mask: [0; 4],
            tick_ms: tick_ms.max(1),
            start_ms,
            current_tick: 0,
            overflow: Vec::new(),
            overflow_sorted: true,
            last_overflow_sort_tick: 0,
            epoch_gen: 0,
        }
    }

    /// Aligns `current_tick` to `now` while keeping `start_ms` phase-locked to
    /// the cache's 1s wheel ticks. Only valid when the wheel has no scheduled items.
    #[inline]
    pub(crate) fn sync_tick(&mut self, now: u64) {
        if now > self.start_ms {
            self.current_tick = (now - self.start_ms) / self.tick_ms;
        } else {
            self.current_tick = 0;
        }
    }

    #[inline]
    pub(crate) fn base_ms(&self) -> u64 {
        self.start_ms
            .saturating_add(self.current_tick.saturating_mul(self.tick_ms))
    }

    #[inline]
    pub(crate) fn bucket(&self, expire_at: u64) -> u64 {
        expire_at.saturating_sub(self.start_ms) / self.tick_ms
    }

    #[inline]
    pub(crate) fn sub_index(&self, expire_at: u64) -> usize {
        sub_index_for(self.base_ms(), expire_at)
    }

    #[inline]
    pub(crate) fn sub_fire_ms(&self, sub_idx: usize) -> u64 {
        self.base_ms()
            .saturating_add((sub_idx as u64).saturating_mul(SUB_TICK_MS))
    }

    #[inline]
    fn clear_sub_bit(&mut self, idx: usize) {
        self.sub_mask[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub(crate) fn has_sub_bit(&self, idx: usize) -> bool {
        (self.sub_mask[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub(crate) fn classify(&self, expire_at: u64) -> (u64, ScheduleTier) {
        let b = self.bucket(expire_at);
        if b <= self.current_tick {
            return (b, ScheduleTier::Sub);
        }
        let delta = b - self.current_tick;
        if delta <= self.wheel_size as u64 {
            (b, ScheduleTier::Wheel)
        } else {
            (b, ScheduleTier::Overflow)
        }
    }

    /// Inserts `(key, version, expire_at)` using a precomputed `(bucket, tier)`
    /// from [`classify`](Self::classify), avoiding redundant division on the
    /// write hot path. Returns `Some(sub_fire_ms)` when `tier == ScheduleTier::Sub`.
    pub(crate) fn add_classified(
        &mut self,
        key: K,
        version: u64,
        expire_at: u64,
        bucket: u64,
        tier: ScheduleTier,
    ) -> Option<NonZeroU64> {
        match tier {
            ScheduleTier::Sub => {
                let base_ms = self.base_ms();
                let sub_idx = push_sub_slot(
                    &mut self.sub_slots,
                    &mut self.sub_mask,
                    base_ms,
                    expire_at,
                    WheelItem { key, version },
                );
                NonZeroU64::new(self.sub_fire_ms(sub_idx))
            }
            ScheduleTier::Wheel => {
                ensure_slots(&mut self.slots, self.wheel_size);
                let idx = (bucket % self.wheel_size as u64) as usize;
                self.slots[idx].push(WheelItem { key, version });
                None
            }
            ScheduleTier::Overflow => {
                self.overflow.push(ExpireItem {
                    key,
                    version,
                    expire_at,
                });
                self.overflow_sorted = false;
                None
            }
        }
    }

    /// Returns the earliest scheduled 5ms sub-slot fire timestamp in O(1)
    /// using `trailing_zeros()`, or `0` if no sub-slots are occupied.
    #[inline]
    pub(crate) fn next_sub_expire_ms(&self) -> u64 {
        for (word_idx, &word) in self.sub_mask.iter().enumerate() {
            if word != 0 {
                let sub_idx = (word_idx << 6) + word.trailing_zeros() as usize;
                return self.sub_fire_ms(sub_idx);
            }
        }
        0
    }

    /// Drains all occupied sub-slots with index `<= max_sub` (inclusive) using
    /// the bitset, passing owned `key` to `on_expire` for single-lookup removal.
    fn drain_sub_up_to<F>(&mut self, max_sub: usize, on_expire: &mut F) -> bool
    where
        F: FnMut(K, u64) -> bool,
    {
        let max_sub = max_sub.min(SUB_WHEEL_SLOTS - 1);
        let max_word = max_sub >> 6;
        let mut did_work = false;

        for word_idx in 0..=max_word {
            let mut word = self.sub_mask[word_idx];
            if word == 0 {
                continue;
            }
            if word_idx == max_word {
                let rem = max_sub & 63;
                if rem < 63 {
                    word &= (1u64 << (rem + 1)) - 1;
                }
            }
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let sub_idx = (word_idx << 6) + tz;
                if self.drain_sub_slot(sub_idx, on_expire) {
                    did_work = true;
                }
                word &= word - 1;
            }
        }
        did_work
    }

    fn drain_sub_slot<F>(&mut self, sub_idx: usize, on_expire: &mut F) -> bool
    where
        F: FnMut(K, u64) -> bool,
    {
        self.clear_sub_bit(sub_idx);
        let slot = &mut self.sub_slots[sub_idx];
        if slot.is_empty() {
            return false;
        }
        let mut did_work = false;
        for item in slot.drain(..) {
            if on_expire(item.key, item.version) {
                did_work = true;
            }
        }
        if slot.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
            *slot = Vec::new();
        }
        did_work
    }

    /// Drains all 5ms sub-slots due at or before `now`, passing owned `key` to
    /// `on_expire` so callers can remove via a single `HashMap::entry` lookup.
    pub(crate) fn expire_sub<F>(&mut self, now: u64, mut on_expire: F) -> bool
    where
        F: FnMut(K, u64) -> bool,
    {
        let base = self.base_ms();
        if now < base {
            return false;
        }
        let max_sub = ((now - base) / SUB_TICK_MS) as usize;
        self.drain_sub_up_to(max_sub, &mut on_expire)
    }

    /// Advances the 1s wheel up to `now`:
    /// 1. Drains all remaining sub-slots of the finishing 1s bucket (all `<= now`).
    /// 2. Advances `current_tick` and drains each due 1s wheel slot; live entries
    ///    with remaining sub-second TTL promote directly into `sub_slots` in O(1)
    ///    with their version tier flag updated.
    /// 3. Promotes live overflow entries on revolution boundaries (filtering
    ///    zombies and updating version tier flags).
    /// 4. Drains any newly promoted sub-slots already due at `now`.
    ///
    /// Returns `true` if any live expiration or promotion occurred.
    pub(crate) fn advance<F>(&mut self, now: u64, mut on_item: F) -> bool
    where
        F: FnMut(&K, u64, Option<ScheduleTier>) -> SlotOutcome,
    {
        if now <= self.start_ms {
            return false;
        }
        let now_tick = (now - self.start_ms) / self.tick_ms;
        if now_tick <= self.current_tick {
            return self.expire_sub(now, |k, v| {
                matches!(on_item(&k, v, None), SlotOutcome::Expired)
            });
        }

        // Drain all remaining sub-slots from the finishing 1s bucket before shifting base_ms.
        let mut did_work = self.drain_sub_up_to(SUB_WHEEL_SLOTS - 1, &mut |k, v| {
            matches!(on_item(&k, v, None), SlotOutcome::Expired)
        });

        let n = self.wheel_size as u64;
        if self.slots.is_empty() && self.overflow.is_empty() {
            self.current_tick = now_tick;
        } else if now_tick - self.current_tick >= n {
            self.current_tick = now_tick;
            for idx in 0..self.slots.len() {
                if self.drain_slot(idx, &mut on_item) {
                    did_work = true;
                }
            }
            if self.promote_overflow(now, &mut on_item) {
                did_work = true;
            }
        } else {
            while self.current_tick < now_tick {
                self.current_tick += 1;
                if !self.slots.is_empty() {
                    let idx = (self.current_tick % n) as usize;
                    if self.drain_slot(idx, &mut on_item) {
                        did_work = true;
                    }
                }
                if self.current_tick.is_multiple_of(n) && self.promote_overflow(now, &mut on_item) {
                    did_work = true;
                }
            }
        }

        if self.expire_sub(now, |k, v| {
            matches!(on_item(&k, v, None), SlotOutcome::Expired)
        }) {
            did_work = true;
        }
        did_work
    }

    fn drain_slot<F>(&mut self, idx: usize, on_item: &mut F) -> bool
    where
        F: FnMut(&K, u64, Option<ScheduleTier>) -> SlotOutcome,
    {
        let base_ms = self.base_ms();
        let slot = &mut self.slots[idx];
        if slot.is_empty() {
            return false;
        }
        let sub_slots = &mut self.sub_slots;
        let sub_mask = &mut self.sub_mask;
        let mut did_work = false;
        // Main 1s slots sit idle for an entire wheel revolution (default 1h);
        // release their Vec buffers immediately upon drain while keeping small
        // buffer reuse for high-frequency 5ms sub-slots.
        for mut item in std::mem::take(slot) {
            match on_item(&item.key, item.version, Some(ScheduleTier::Sub)) {
                SlotOutcome::Stale => {}
                SlotOutcome::Expired => did_work = true,
                SlotOutcome::Promote { expire_at, version } => {
                    item.version = version;
                    push_sub_slot(sub_slots, sub_mask, base_ms, expire_at, item);
                    did_work = true;
                }
            }
        }
        did_work
    }

    /// Reports whether this wheel tick should detach and pre-sort `overflow`
    /// outside the shard lock:
    /// - Always triggers inside `PRE_SORT_WINDOW_TICKS` before revolution (even
    ///   when `did_work` is true) so busy shards avoid in-lock revolution sorts.
    /// - Otherwise triggers on idle ticks (`!did_work`) after `PRE_SORT_COOLDOWN_TICKS`.
    pub(crate) fn should_pre_sort_overflow(&self, did_work: bool) -> bool {
        if self.overflow_sorted || self.overflow.is_empty() {
            return false;
        }
        let n = self.wheel_size as u64;
        let ticks_until_rev = n - (self.current_tick % n);
        if ticks_until_rev <= PRE_SORT_WINDOW_TICKS {
            return true;
        }
        !did_work
            && self
                .current_tick
                .saturating_sub(self.last_overflow_sort_tick)
                >= PRE_SORT_COOLDOWN_TICKS
    }

    /// Detaches `overflow` so the caller can sort it completely outside the
    /// shard lock without blocking concurrent `get` / `set` operations.
    pub(crate) fn take_overflow_for_sort(&mut self) -> (Vec<ExpireItem<K>>, u64) {
        let batch = std::mem::take(&mut self.overflow);
        self.overflow_sorted = true;
        self.last_overflow_sort_tick = self.current_tick;
        (batch, self.epoch_gen)
    }

    /// Re-attaches an off-lock sorted overflow batch. If `reset` occurred while
    /// sorting (`epoch_gen` changed), the stale batch is discarded.
    pub(crate) fn return_sorted_overflow(
        &mut self,
        mut sorted_batch: Vec<ExpireItem<K>>,
        epoch_gen: u64,
    ) {
        if self.epoch_gen != epoch_gen {
            return;
        }
        if self.overflow.is_empty() {
            self.overflow = sorted_batch;
            self.overflow_sorted = true;
            return;
        }
        // Concurrent inserts appended new entries while sorting; preserve the
        // sorted prefix so subsequent sorts finish quickly.
        sorted_batch.append(&mut self.overflow);
        self.overflow = sorted_batch;
        self.overflow_sorted = false;
    }

    fn sort_overflow(&mut self) {
        sort_expire_items_desc(&mut self.overflow);
        self.overflow_sorted = true;
        self.last_overflow_sort_tick = self.current_tick;
    }

    fn promote_overflow<F>(&mut self, now: u64, on_item: &mut F) -> bool
    where
        F: FnMut(&K, u64, Option<ScheduleTier>) -> SlotOutcome,
    {
        if self.overflow.is_empty() {
            return false;
        }
        if !self.overflow_sorted {
            self.sort_overflow();
        }

        let wheel_size = self.wheel_size;
        let n = wheel_size as u64;
        // Promote items with bucket <= current_tick + n,
        // i.e., expire_at < start_ms + (current_tick + n + 1) * tick_ms.
        let window_end = self
            .current_tick
            .checked_add(n)
            .and_then(|v| v.checked_add(1))
            .and_then(|ticks| ticks.checked_mul(self.tick_ms))
            .and_then(|span| self.start_ms.checked_add(span))
            .map_or(u64::MAX, |end| end - 1);

        let cut = self
            .overflow
            .partition_point(|item| item.expire_at > window_end);
        if cut == self.overflow.len() {
            return false;
        }

        let start_ms = self.start_ms;
        let tick_ms = self.tick_ms;
        let current_tick = self.current_tick;
        let base_ms = self.base_ms();
        let slots = &mut self.slots;
        let sub_slots = &mut self.sub_slots;
        let sub_mask = &mut self.sub_mask;
        let mut did_work = false;

        for item in self.overflow.drain(cut..) {
            if item.expire_at <= now {
                if matches!(on_item(&item.key, item.version, None), SlotOutcome::Expired) {
                    did_work = true;
                }
                continue;
            }
            let b = item.expire_at.saturating_sub(start_ms) / tick_ms;
            let target_tier = if b <= current_tick {
                ScheduleTier::Sub
            } else {
                ScheduleTier::Wheel
            };
            match on_item(&item.key, item.version, Some(target_tier)) {
                SlotOutcome::Stale => {}
                SlotOutcome::Expired => did_work = true,
                SlotOutcome::Promote { expire_at, version } => {
                    let wheel_item = WheelItem {
                        key: item.key,
                        version,
                    };
                    match target_tier {
                        ScheduleTier::Sub => {
                            push_sub_slot(sub_slots, sub_mask, base_ms, expire_at, wheel_item);
                        }
                        ScheduleTier::Wheel => {
                            ensure_slots(slots, wheel_size);
                            let idx = (b % n) as usize;
                            slots[idx].push(wheel_item);
                        }
                        ScheduleTier::Overflow => unreachable!(),
                    }
                    did_work = true;
                }
            }
        }

        self.shrink_overflow_if_empty();
        did_work
    }

    /// Drops zombie entries from `overflow` while preserving its sorted state.
    pub(crate) fn compact_overflow<F>(&mut self, mut is_live: F)
    where
        F: FnMut(&K, u64) -> bool,
    {
        self.overflow
            .retain(|item| is_live(&item.key, item.version));
        self.shrink_overflow_if_empty();
    }

    fn shrink_overflow_if_empty(&mut self) {
        if self.overflow.is_empty() && self.overflow.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
            self.overflow = Vec::new();
        }
    }

    pub(crate) fn reset(&mut self, now: u64) {
        self.slots = Box::default();
        for word_idx in 0..self.sub_mask.len() {
            let mut word = self.sub_mask[word_idx];
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let sub_idx = (word_idx << 6) + tz;
                let slot = &mut self.sub_slots[sub_idx];
                slot.clear();
                if slot.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
                    *slot = Vec::new();
                }
                word &= word - 1;
            }
            self.sub_mask[word_idx] = 0;
        }

        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
        self.shrink_overflow_if_empty();
        self.overflow_sorted = true;
        self.sync_tick(now);
        self.last_overflow_sort_tick = self.current_tick;
        self.epoch_gen = self.epoch_gen.wrapping_add(1);
    }
}

#[inline]
fn ensure_slots<K>(slots: &mut Box<[Vec<WheelItem<K>>]>, wheel_size: usize) {
    if slots.is_empty() {
        let mut v = Vec::with_capacity(wheel_size);
        v.resize_with(wheel_size, Vec::new);
        *slots = v.into_boxed_slice();
    }
}

#[inline]
fn sub_index_for(base_ms: u64, expire_at: u64) -> usize {
    let offset = expire_at.saturating_sub(base_ms);
    if offset == 0 {
        return 0;
    }
    (offset.div_ceil(SUB_TICK_MS) as usize).min(SUB_WHEEL_SLOTS - 1)
}

#[inline]
fn push_sub_slot<K>(
    sub_slots: &mut Box<[Vec<WheelItem<K>>]>,
    sub_mask: &mut [u64; 4],
    base_ms: u64,
    expire_at: u64,
    item: WheelItem<K>,
) -> usize {
    if sub_slots.is_empty() {
        let mut slots = Vec::with_capacity(SUB_WHEEL_SLOTS);
        slots.resize_with(SUB_WHEEL_SLOTS, Vec::new);
        *sub_slots = slots.into_boxed_slice();
    }
    let sub_idx = sub_index_for(base_ms, expire_at);
    sub_slots[sub_idx].push(item);
    sub_mask[sub_idx >> 6] |= 1u64 << (sub_idx & 63);
    sub_idx
}

/// Sorts `ExpireItem` slices in descending `expire_at` order so the earliest
/// expirations sit at the tail for O(1) popping.
pub(crate) fn sort_expire_items_desc<K>(items: &mut [ExpireItem<K>]) {
    items.sort_unstable_by_key(|item| Reverse(item.expire_at));
}
