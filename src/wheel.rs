pub(crate) const SLOT_SHRINK_CAP_THRESHOLD: usize = 4096;
pub(crate) const OVERFLOW_COMPACT_MIN_LEN: usize = 64;

pub(crate) struct WheelItem<K> {
    pub(crate) key: K,
    pub(crate) version: u64,
}

pub(crate) struct OverflowItem<K> {
    pub(crate) key: K,
    pub(crate) version: u64,
    pub(crate) expire_at: u64,
}

/// Single-layer time wheel with a lazily-sorted overflow buffer for a single shard.
///
/// Near-term expirations (within one full wheel revolution) live in O(1) wheel
/// slots. Longer TTLs are appended to `overflow` in O(1) and lazily sorted in
/// **descending** `expire_at` order on wheel revolution, popping promotable or
/// expired items from the tail.
pub(crate) struct TimeWheel<K> {
    pub(crate) slots: Vec<Vec<WheelItem<K>>>,
    pub(crate) tick_ns: u64,
    pub(crate) start_ns: u64,
    pub(crate) current_tick: u64,
    pub(crate) overflow: Vec<OverflowItem<K>>,
    pub(crate) sorted: bool,
}

impl<K> TimeWheel<K> {
    pub(crate) fn new(wheel_size: usize, tick_ns: u64, start_ns: u64) -> Self {
        let mut slots = Vec::with_capacity(wheel_size);
        for _ in 0..wheel_size {
            slots.push(Vec::new());
        }
        Self {
            slots,
            tick_ns: tick_ns.max(1),
            start_ns,
            current_tick: 0,
            overflow: Vec::new(),
            sorted: true,
        }
    }

    #[inline]
    pub(crate) fn target_tick(&self, expire_at: u64) -> u64 {
        let diff = expire_at.saturating_sub(self.start_ns);
        if diff == 0 {
            return 0;
        }
        diff.div_ceil(self.tick_ns)
    }

    #[inline]
    pub(crate) fn scheduled_tick(&self, expire_at: u64) -> (u64, bool) {
        let mut t = self.target_tick(expire_at);
        if t <= self.current_tick {
            t = self.current_tick + 1;
        }
        let delta = t - self.current_tick;
        if delta <= self.slots.len() as u64 {
            (t, true)
        } else {
            (t, false)
        }
    }

    /// Schedules `(key, version)` for expiration and returns `true` if placed
    /// directly in a wheel slot, or `false` if appended to overflow.
    pub(crate) fn add(&mut self, key: K, version: u64, expire_at: u64) -> bool {
        let (t, in_wheel) = self.scheduled_tick(expire_at);
        if in_wheel {
            let idx = (t % self.slots.len() as u64) as usize;
            self.slots[idx].push(WheelItem { key, version });
            return true;
        }
        self.overflow.push(OverflowItem {
            key,
            version,
            expire_at,
        });
        self.sorted = false;
        false
    }

    pub(crate) fn advance<F>(&mut self, now: u64, mut on_expire: F)
    where
        F: FnMut(K, u64),
    {
        if now <= self.start_ns {
            return;
        }
        let now_tick = (now - self.start_ns) / self.tick_ns;
        if now_tick <= self.current_tick {
            return;
        }
        let n = self.slots.len() as u64;
        if now_tick - self.current_tick >= n {
            for idx in 0..self.slots.len() {
                self.drain_slot(idx, &mut on_expire);
            }
            self.current_tick = now_tick;
            self.promote_overflow(now, &mut on_expire);
            return;
        }
        while self.current_tick < now_tick {
            self.current_tick += 1;
            let idx = (self.current_tick % n) as usize;
            self.drain_slot(idx, &mut on_expire);
            if self.current_tick.is_multiple_of(n) {
                self.promote_overflow(now, &mut on_expire);
            }
        }
    }

    fn drain_slot<F>(&mut self, idx: usize, on_expire: &mut F)
    where
        F: FnMut(K, u64),
    {
        let slot = &mut self.slots[idx];
        if slot.is_empty() {
            return;
        }
        for item in slot.drain(..) {
            on_expire(item.key, item.version);
        }
        if slot.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
            *slot = Vec::new();
        }
    }

    fn promote_overflow<F>(&mut self, now: u64, on_expire: &mut F)
    where
        F: FnMut(K, u64),
    {
        if self.overflow.is_empty() {
            return;
        }
        if !self.sorted {
            // Descending by expire_at so earliest expirations sit at the tail.
            self.overflow
                .sort_unstable_by_key(|a| std::cmp::Reverse(a.expire_at));
            self.sorted = true;
        }

        let n = self.slots.len() as u64;
        let window_ticks = self.current_tick.saturating_add(n);
        let window_end = self
            .start_ns
            .saturating_add(window_ticks.saturating_mul(self.tick_ns));

        // Binary search for the first index where expire_at <= window_end.
        let cut = self
            .overflow
            .partition_point(|item| item.expire_at > window_end);
        if cut == self.overflow.len() {
            return;
        }

        let start_ns = self.start_ns;
        let tick_ns = self.tick_ns;
        let current_tick = self.current_tick;
        let slots = &mut self.slots;

        for item in self.overflow.drain(cut..) {
            if item.expire_at <= now {
                on_expire(item.key, item.version);
                continue;
            }
            let diff = item.expire_at.saturating_sub(start_ns);
            let mut t = if diff == 0 { 0 } else { diff.div_ceil(tick_ns) };
            if t <= current_tick {
                t = current_tick + 1;
            }
            let idx = (t % n) as usize;
            slots[idx].push(WheelItem {
                key: item.key,
                version: item.version,
            });
        }

        self.shrink_overflow_if_empty();
    }

    /// Drops zombie entries (overwritten or deleted keys) from the overflow
    /// buffer while preserving its sorted state.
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
        for slot in &mut self.slots {
            if !slot.is_empty() {
                slot.clear();
                if slot.capacity() > SLOT_SHRINK_CAP_THRESHOLD {
                    *slot = Vec::new();
                }
            }
        }
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
        self.shrink_overflow_if_empty();
        self.sorted = true;
        self.start_ns = now;
        self.current_tick = 0;
    }
}
