use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::cache::{AdaptiveScheduler, CacheInner, WakeupState};
use crate::config::{Config, EVICT_WORKER_CHUNK_SIZE, FIXED_TICK_MS};
use crate::shard::{Clock, Shard};
use crate::wheel::{ScheduleTier, TimeWheel};
use crate::{Cache, EvictReason, Expiry, NO_TTL};

/// Deterministic driver over a mock millisecond clock that executes the exact
/// same [`AdaptiveScheduler`] logic as the live background thread.
struct MockDriver {
    clock_ms: Arc<AtomicU64>,
    scheduler: AdaptiveScheduler,
}

impl MockDriver {
    fn new(clock: &Clock, clock_ms: Arc<AtomicU64>) -> Self {
        Self {
            clock_ms,
            scheduler: AdaptiveScheduler::new(clock.now_ms()),
        }
    }

    fn sleep<K, V>(&mut self, cache: &Cache<K, V>, delta: Duration)
    where
        K: Eq + std::hash::Hash + Clone,
    {
        let start = self.clock_ms.load(Ordering::Acquire);
        let delta_ms = delta.as_millis() as u64;
        let target = start.saturating_add(delta_ms);
        let mut evict_buf = Vec::new();

        // For huge multi-hour test jumps (> 2 minutes), fast-forward directly to
        // exercise the `now_tick - current_tick >= wheel_size` branch cleanly.
        if delta_ms > 120_000 {
            self.clock_ms.store(target, Ordering::Release);
            let now = cache.inner.clock.now_ms();
            let _ = self.scheduler.step(&cache.inner, now, &mut evict_buf);
            return;
        }

        // Compute the immediate next scheduled wakeup at current mock time
        // (picking up any sub-wheel entries inserted since the last step).
        let Some(mut next_fire) =
            self.scheduler
                .step(&cache.inner, cache.inner.clock.now_ms(), &mut evict_buf)
        else {
            return;
        };

        // `Clock::now_ms()` returns `clock_ms + 1` (NonZeroU64), so
        // `target_now_ms = target + 1`.
        let target_now_ms = target.saturating_add(1);
        while next_fire <= target_now_ms {
            let new_clock_ms = next_fire.saturating_sub(1);
            if new_clock_ms > self.clock_ms.load(Ordering::Acquire) {
                self.clock_ms.store(new_clock_ms, Ordering::Release);
            }
            let Some(fire) =
                self.scheduler
                    .step(&cache.inner, cache.inner.clock.now_ms(), &mut evict_buf)
            else {
                return;
            };
            if fire <= next_fire {
                if fire == next_fire && next_fire == target_now_ms {
                    break;
                }
                next_fire = fire.max(next_fire + 1);
            } else {
                next_fire = fire;
            }
        }
        self.clock_ms.store(target, Ordering::Release);
    }
}

#[test]
fn test_basic_set_get_delete_clear() {
    let c = Cache::<String, i32>::builder()
        .shards(4)
        .default_ttl(NO_TTL)
        .build();

    assert_eq!(c.get("missing"), None);

    c.set("a".into(), 1);
    c.with_ttl(Duration::from_secs(60)).set("b".into(), 2);

    assert_eq!(c.get("a"), Some(1));
    assert_eq!(c.get("b"), Some(2));
    assert_eq!(c.get_with("a", |v| *v + 10), Some(11));
    assert!(c.has("a"));
    assert!(!c.has("missing"));
    assert_eq!(c.len(), 2);

    c.delete("a");
    assert_eq!(c.get("a"), None);
    assert_eq!(c.len(), 1);

    c.clear();
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    c.close();
}

#[test]
fn test_default_ttl() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .default_ttl(Duration::from_secs(5))
        .wheel_size(60)
        .build_with_mock_clock(clock);

    c.set("default".into(), "v1".into());
    c.with_ttl(NO_TTL).set("perm".into(), "v2".into());
    assert!(c.set_if("nx".into(), "v3".into(), |cur| cur.is_none()));

    // Touch renews "default" after 3s with another 5s default TTL.
    driver.sleep(&c, Duration::from_secs(3));
    assert!(c.touch("default"));

    // At t=6s: "nx" expired (5s), "default" still alive (renewed at 3s -> 8s), "perm" alive.
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get("nx"), None);
    assert_eq!(c.get("default"), Some("v1".into()));
    assert_eq!(c.get_with_ttl("perm"), Some(("v2".into(), Expiry::Never)));

    // At t=9s: "default" expired, "perm" still alive.
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get("default"), None);
    assert!(c.has("perm"));
}

#[test]
fn test_panic_without_default_ttl() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let c = Cache::<String, i32>::builder().shards(4).build();

    assert!(catch_unwind(AssertUnwindSafe(|| c.set("k".into(), 1))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| c.set_if("k".into(), 1, |cur| cur.is_none()))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| c.touch("k"))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| c.touch_if("k", |_| true))).is_err());
    assert!(
        catch_unwind(|| {
            Cache::<String, i32>::builder()
                .default_ttl(Duration::ZERO)
                .build()
        })
        .is_err()
    );

    // with_ttl scope methods must still work without default_ttl.
    c.with_ttl(Duration::from_secs(60)).set("k".into(), 1);
    assert_eq!(c.get("k"), Some(1));
    assert!(c.with_ttl(Duration::from_secs(60)).touch_if("k", |&v| v == 1));
    c.close();
}

#[test]
fn test_composite_struct_key() {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct CompositeKey {
        tenant: &'static str,
        id: i64,
    }

    let c = Cache::<CompositeKey, String>::builder()
        .shards(8)
        .default_ttl(NO_TTL)
        .build();

    let k = CompositeKey {
        tenant: "acme",
        id: 42,
    };
    c.set(k.clone(), "hello".into());
    assert_eq!(c.get(&k), Some("hello".into()));
}

#[test]
fn test_lazy_expiration_before_tick() {
    let (clock, ms) = Clock::mock();
    let start_ms = clock.now_ms();
    let s = Shard::<String, String>::new(clock, &Config::default(), 0, None, start_ms);

    s.set(
        "k".into(),
        "v".into(),
        Expiry::After(Duration::from_millis(500)),
        |_| {},
    );
    assert_eq!(
        s.get_with("k", Clone::clone).map(|(v, _)| v),
        Some("v".into())
    );

    // Advance past TTL without running any background tick.
    ms.fetch_add(500, Ordering::AcqRel);
    assert!(s.get_with("k", Clone::clone).is_none());
    assert!(!s.has("k"));
}

#[test]
fn test_sub_tick_precision_within_5ms() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));

    let ttls = [
        Duration::from_millis(20),
        Duration::from_millis(50),
        Duration::from_millis(350),
        Duration::from_millis(1250),
        Duration::from_millis(3250),
        Duration::from_millis(12350), // overflow -> wheel -> sub-wheel
    ];

    let fired_at: Arc<Vec<AtomicU64>> =
        Arc::new((0..ttls.len()).map(|_| AtomicU64::new(0)).collect());
    let fired_ref = Arc::clone(&fired_at);
    let clock_ref = Arc::clone(&ms);

    // 10s wheel window: tests sub-wheel (<1s), wheel (1..10s), and overflow (>10s)
    // using zero-byte values `()` or index payload with a single cache-level on_evict.
    let c = Cache::<String, usize>::builder()
        .shards(4)
        .wheel_size(10)
        .on_evict(move |key, idx, reason| {
            if reason == EvictReason::Expired {
                assert_eq!(key, format!("k-{idx}"));
                fired_ref[idx].store(clock_ref.load(Ordering::Acquire), Ordering::Release);
            }
        })
        .build_with_mock_clock(clock);

    for (i, &ttl) in ttls.iter().enumerate() {
        c.with_ttl(ttl).set(format!("k-{i}"), i);
    }

    driver.sleep(&c, Duration::from_secs(13));

    for (i, &ttl) in ttls.iter().enumerate() {
        let want_ms = ttl.as_millis() as u64;
        let got_ms = fired_at[i].load(Ordering::Acquire);
        assert!(
            got_ms >= want_ms && got_ms - want_ms <= 5,
            "ttl {ttl:?}: fired at {got_ms}ms, want [{want_ms}ms, {}ms]",
            want_ms + 5
        );
    }
    assert_eq!(c.len(), 0);
}

#[test]
fn test_burst_short_ttls_coalesced_within_5ms() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));

    const COUNT: usize = 200;
    let fired_at: Arc<Vec<AtomicU64>> = Arc::new((0..COUNT).map(|_| AtomicU64::new(0)).collect());
    let fired_ref = Arc::clone(&fired_at);
    let clock_ref = Arc::clone(&ms);

    // Zero-byte value `()` keyed delayed-task wheel.
    let c = Cache::<usize, ()>::builder()
        .shards(8)
        .wheel_size(16)
        .on_evict(move |key, (), reason| {
            if reason == EvictReason::Expired {
                fired_ref[key].store(clock_ref.load(Ordering::Acquire), Ordering::Release);
            }
        })
        .build_with_mock_clock(clock);

    for i in 0..COUNT {
        c.with_ttl(Duration::from_millis((i + 1) as u64)).set(i, ());
    }

    driver.sleep(&c, Duration::from_millis(250));

    for (i, slot) in fired_at.iter().enumerate() {
        let want_ms = (i + 1) as u64;
        let got_ms = slot.load(Ordering::Acquire);
        assert!(
            got_ms >= want_ms && got_ms - want_ms <= 5,
            "item {i} (ttl={want_ms}ms): fired at {got_ms}ms, want [{want_ms}ms, {}ms]",
            want_ms + 5
        );
    }
    assert_eq!(c.len(), 0);
}

#[test]
fn test_idle_tick_pre_sorts_overflow() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(60)
        .build_with_mock_clock(clock);

    // Add unsorted long-TTL entries (> 60s) into overflow.
    c.with_ttl(Duration::from_secs(3 * 3600)).set("long3".into(), "3".into());
    c.with_ttl(Duration::from_secs(3600)).set("long1".into(), "1".into());
    c.with_ttl(Duration::from_secs(2 * 3600)).set("long2".into(), "2".into());

    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(!state.wheel.overflow_sorted);
    }

    // Advance 35 idle ticks (well before the 60s wheel revolution).
    driver.sleep(&c, Duration::from_secs(35));

    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(
            state.wheel.overflow_sorted,
            "expected idle wheel tick to pre-sort overflow before revolution"
        );
    }
}

#[test]
fn test_time_wheel_proactive_expiration() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(10)
        .build_with_mock_clock(clock);

    c.with_ttl(Duration::from_secs(3)).set("short".into(), 100);
    assert_eq!(c.get("short"), Some(100));

    driver.sleep(&c, Duration::from_secs(4));
    assert_eq!(c.len(), 0);
    assert_eq!(c.get("short"), None);
}

#[test]
fn test_overflow_lazy_sort_and_promotion() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(60)
        .build_with_mock_clock(clock);

    // Insert long-TTL keys in unsorted order so they land in overflow.
    c.with_ttl(Duration::from_secs(7 * 24 * 3600)).set("week".into(), "7d".into());
    c.with_ttl(Duration::from_secs(2 * 3600)).set("two_hours".into(), "2h".into());
    c.with_ttl(Duration::from_secs(90)).set("ninety_sec".into(), "90s".into());
    c.with_ttl(Duration::from_secs(180)).set("three_min".into(), "3m".into());
    assert_eq!(c.len(), 4);

    // Advance 95s: "ninety_sec" promoted at 60s and expired at 90s.
    driver.sleep(&c, Duration::from_secs(95));
    assert_eq!(c.get("ninety_sec"), None);
    assert_eq!(c.get("three_min"), Some("3m".into()));

    // Advance 2 hours.
    driver.sleep(&c, Duration::from_secs(2 * 3600));
    assert_eq!(c.get("three_min"), None);
    assert_eq!(c.get("two_hours"), None);
    assert_eq!(c.get("week"), Some("7d".into()));

    // Advance 7 days.
    driver.sleep(&c, Duration::from_secs(7 * 24 * 3600));
    assert_eq!(c.len(), 0);
}

#[test]
fn test_overwrite_zombie_does_not_delete_new_value() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(16)
        .build_with_mock_clock(clock);

    c.with_ttl(Duration::from_secs(2)).set("k".into(), "v1".into());
    driver.sleep(&c, Duration::from_secs(1));

    // Overwrite with longer TTL before v1 expires.
    c.with_ttl(Duration::from_secs(10)).set("k".into(), "v2".into());

    // Advance past v1's original expiration (2s).
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get("k"), Some("v2".into()));

    // Advance past v2's expiration.
    driver.sleep(&c, Duration::from_secs(9));
    assert_eq!(c.get("k"), None);
}

#[test]
fn test_overflow_zombie_compaction() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(10)
        .build_with_mock_clock(clock);

    for i in 0..200 {
        c.with_ttl(Duration::from_secs(3600)).set("hot".into(), i);
    }
    assert_eq!(c.get("hot"), Some(199));
    assert_eq!(c.len(), 1);

    driver.sleep(&c, Duration::from_secs(3602));
    assert_eq!(c.len(), 0);
}

#[test]
fn test_get_with_ttl() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .default_ttl(NO_TTL)
        .build_with_mock_clock(clock);

    c.set("perm".into(), "forever".into());
    c.with_ttl(Duration::from_secs(10)).set("temp".into(), "ephemeral".into());

    assert_eq!(
        c.get_with_ttl("perm"),
        Some(("forever".into(), Expiry::Never))
    );

    driver.sleep(&c, Duration::from_secs(3));
    let (v, ttl) = c.get_with_ttl("temp").expect("expected temp to be live");
    assert_eq!(v, "ephemeral");
    assert_eq!(ttl, Expiry::After(Duration::from_secs(7)));
}

#[test]
fn test_max_entries_eviction() {
    let c = Cache::<i32, i32>::builder()
        .shards(1)
        .max_entries(10)
        .default_ttl(Duration::from_secs(60))
        .build();

    for i in 0..50 {
        c.set(i, i * 10);
    }
    assert!(c.len() <= 10, "len = {}, want <= 10", c.len());
}

#[test]
fn test_iter_snapshot_and_early_break() {
    let c = Cache::<String, i32>::builder()
        .shards(4)
        .default_ttl(Duration::from_secs(60))
        .build();

    let want: HashMap<String, i32> = [
        ("a".into(), 1),
        ("b".into(), 2),
        ("c".into(), 3),
        ("d".into(), 4),
    ]
    .into_iter()
    .collect();

    for (k, v) in &want {
        c.set(k.clone(), *v);
    }

    let got: HashMap<String, i32> = c.iter().collect();
    assert_eq!(got, want);

    // Early break must not deadlock.
    let mut count = 0;
    for _ in c.iter() {
        count += 1;
        if count == 2 {
            break;
        }
    }
    assert_eq!(count, 2);
}

#[test]
fn test_close_idempotent_and_safe() {
    let c = Arc::new(
        Cache::<String, i32>::builder()
            .shards(8)
            .default_ttl(Duration::from_secs(1))
            .build(),
    );

    let mut handles = Vec::new();
    for g in 0..8 {
        let cache = Arc::clone(&c);
        handles.push(thread::spawn(move || {
            for i in 0..200 {
                let k = format!("k-{g}-{i}");
                cache.set(k.clone(), i);
                let _ = cache.get(&k);
                if i % 10 == 0 {
                    cache.delete(&k);
                }
            }
        }));
    }

    thread::sleep(Duration::from_millis(2));
    c.close();
    c.close(); // idempotent

    for h in handles {
        h.join().unwrap();
    }

    c.set("after".into(), 1);
    assert_eq!(c.get("after"), None);
    assert_eq!(c.len(), 0);
}

#[test]
fn test_concurrent_read_write() {
    let c = Arc::new(
        Cache::<i32, i32>::builder()
            .shards(16)
            .default_ttl(Duration::from_secs(60))
            .build(),
    );

    let mut handles = Vec::new();
    for g in 0..16 {
        let cache = Arc::clone(&c);
        handles.push(thread::spawn(move || {
            for i in 0..500 {
                let key = g * 1000 + i;
                cache.set(key, i);
                assert_eq!(cache.get(&key), Some(i));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_same_tick_overwrite_reuses_wheel_slot() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(60)
        .default_ttl(Duration::from_secs(10))
        .build_with_mock_clock(clock);

    for i in 0..1000 {
        c.set("hot".into(), i);
    }

    let total_wheel_items: usize = {
        let state = c.inner.shards[0].state.read().unwrap();
        state.wheel.slots.iter().map(|slot| slot.len()).sum()
    };
    assert_eq!(total_wheel_items, 1);
    assert_eq!(c.get("hot"), Some(999));

    driver.sleep(&c, Duration::from_secs(11));
    assert_eq!(c.get("hot"), None);
}

#[test]
fn test_set_if_insert_if_absent() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(16)
        .build_with_mock_clock(clock);

    assert!(
        c.with_ttl(Duration::from_secs(1))
            .set_if("msg:1".into(), "first".into(), |cur| cur.is_none())
    );
    assert!(
        !c.with_ttl(Duration::from_secs(1))
            .set_if("msg:1".into(), "second".into(), |cur| cur.is_none())
    );
    assert_eq!(c.get("msg:1"), Some("first".into()));

    driver.sleep(&c, Duration::from_millis(1100));
    assert!(
        c.with_ttl(Duration::from_secs(5))
            .set_if("msg:1".into(), "second".into(), |cur| cur.is_none())
    );
    assert_eq!(c.get("msg:1"), Some("second".into()));
}

#[test]
fn test_touch() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(60)
        .build_with_mock_clock(clock);

    assert!(!c.with_ttl(Duration::from_secs(60)).touch("missing"));

    c.with_ttl(Duration::from_secs(3)).set("sess:1".into(), "online".into());
    driver.sleep(&c, Duration::from_secs(2));

    // Renew TTL to 10s before original 3s expiration.
    assert!(c.with_ttl(Duration::from_secs(10)).touch("sess:1"));
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get("sess:1"), Some("online".into()));

    // Touch with NO_TTL removes expiration.
    assert!(c.with_ttl(NO_TTL).touch("sess:1"));
    driver.sleep(&c, Duration::from_secs(30));
    assert_eq!(
        c.get_with_ttl("sess:1"),
        Some(("online".into(), Expiry::Never))
    );

    // Touch with Duration::ZERO expires (deletes) the key immediately.
    assert!(c.with_ttl(Duration::ZERO).touch("sess:1"));
    assert_eq!(c.get("sess:1"), None);
}

#[test]
fn test_zero_ttl_immediate_expire() {
    let c = Cache::<String, String>::builder().shards(4).build();

    c.with_ttl(Duration::ZERO).set("zero".into(), "v".into());
    assert!(!c.has("zero"));

    // Overwriting an existing key with zero TTL deletes it immediately.
    c.with_ttl(Duration::from_secs(60)).set("live".into(), "v1".into());
    c.with_ttl(Duration::ZERO).set("live".into(), "v2".into());
    assert!(!c.has("live"));

    // with_ttl(Duration::ZERO).set_if does not store and does not delete a live key.
    assert!(
        !c.with_ttl(Duration::ZERO)
            .set_if("nx-zero".into(), "v".into(), |cur| cur.is_none())
    );
    c.with_ttl(Duration::from_secs(60))
        .set("nx-live".into(), "v1".into());
    assert!(
        !c.with_ttl(Duration::ZERO)
            .set_if("nx-live".into(), "v2".into(), |_| true)
    );
    assert_eq!(c.get("nx-live"), Some("v1".into()));
}

#[test]
fn test_overflow_shrink_on_empty() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<i32, i32>::builder()
        .shards(1)
        .wheel_size(10)
        .default_ttl(Duration::from_secs(60))
        .build_with_mock_clock(clock);

    for i in 0..5000 {
        c.set(i, i);
    }

    driver.sleep(&c, Duration::from_secs(70));

    let state = c.inner.shards[0].state.read().unwrap();
    assert_eq!(state.wheel.overflow.len(), 0);
    assert_eq!(state.wheel.overflow.capacity(), 0);
}

#[test]
fn test_on_evict_reasons_and_owned_kv() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let events: Arc<Mutex<Vec<(String, String, EvictReason)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(60)
        .max_entries(3)
        .on_evict(move |key, value, reason| {
            events_cb.lock().unwrap().push((key, value, reason));
        })
        .build_with_mock_clock(clock);

    // 1. Replaced
    c.with_ttl(Duration::from_secs(60)).set("k1".into(), "v-replaced".into());
    c.with_ttl(Duration::from_secs(60)).set("k1".into(), "v-deleted".into());
    assert_eq!(
        events.lock().unwrap().pop(),
        Some(("k1".into(), "v-replaced".into(), EvictReason::Replaced))
    );

    // 2. Deleted
    c.delete("k1");
    assert_eq!(
        events.lock().unwrap().pop(),
        Some(("k1".into(), "v-deleted".into(), EvictReason::Deleted))
    );

    // 3. Expired (proactive wheel tick)
    c.with_ttl(Duration::from_secs(2)).set("exp".into(), "v-expired".into());
    driver.sleep(&c, Duration::from_millis(2010));
    assert_eq!(
        events.lock().unwrap().pop(),
        Some(("exp".into(), "v-expired".into(), EvictReason::Expired))
    );

    // 4. Capacity (max_entries = 3)
    for idx in 0..4 {
        c.with_ttl(Duration::from_secs(60))
            .set(format!("c{idx}"), format!("val-{idx}"));
    }
    let cap_ev = events.lock().unwrap().pop().expect("expected 1 capacity eviction");
    assert_eq!(cap_ev.2, EvictReason::Capacity);
    assert!(cap_ev.0.starts_with('c'));
    assert!(cap_ev.1.starts_with("val-"));

    // 5. Closed (drains remaining live entries on close, idempotent)
    c.clear();
    events.lock().unwrap().clear();
    c.with_ttl(NO_TTL).set("stay".into(), "v-closed".into());
    c.close();
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("stay".into(), "v-closed".into(), EvictReason::Closed)]
    );

    // Calling close again must not double-evict.
    c.close();
    assert_eq!(events.lock().unwrap().len(), 1);
}

#[test]
fn test_on_evict_reentrant_no_deadlock() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let calls = Arc::new(AtomicI32::new(0));
    let cache_slot: Arc<OnceLock<Arc<Cache<String, i32>>>> = Arc::new(OnceLock::new());

    let slot_cb = Arc::clone(&cache_slot);
    let calls_cb = Arc::clone(&calls);
    let c = Arc::new(
        Cache::<String, i32>::builder()
            .shards(1)
            .wheel_size(16)
            .on_evict(move |key, val, reason| {
                if reason == EvictReason::Expired && key == "k" {
                    assert_eq!(val, 42);
                    calls_cb.fetch_add(1, Ordering::AcqRel);
                    // Re-enter Cache methods from inside on_evict; must never deadlock.
                    let cache = slot_cb.get().unwrap();
                    let _ = cache.len();
                    let _ = cache.has("other");
                    cache.with_ttl(Duration::from_secs(60)).set("reborn".into(), 99);
                }
            })
            .build_with_mock_clock(clock),
    );
    let _ = cache_slot.set(Arc::clone(&c));

    c.with_ttl(Duration::from_millis(1500)).set("k".into(), 42);
    driver.sleep(&c, Duration::from_millis(1510));

    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(c.get("reborn"), Some(99));
}

#[test]
fn test_take_transfers_ownership_without_on_evict() {
    let (clock, ms) = Clock::mock();
    let events: Arc<Mutex<Vec<(String, String, EvictReason)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let c = Cache::<String, String>::builder()
        .shards(1)
        .wheel_size(16)
        .on_evict(move |k, v, r| {
            events_cb.lock().unwrap().push((k, v, r));
        })
        .build_with_mock_clock(clock.clone());

    c.with_ttl(Duration::from_secs(60)).set("live".into(), "payload".into());

    assert_eq!(c.take("live"), Some("payload".into()));
    assert!(events.lock().unwrap().is_empty());
    assert!(!c.has("live"));
    assert!(c.take("live").is_none());

    // Take on a lazily expired entry directly (before background tick) returns
    // None and fires EvictReason::Expired once with owned (key, value).
    let shard_events: Arc<Mutex<Vec<(String, String, EvictReason)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let shard_cb = Arc::clone(&shard_events);
    let start_ms = clock.now_ms();
    let s = Shard::<String, String>::new(
        clock,
        &Config::default(),
        0,
        Some(Arc::new(move |k, v, r| {
            shard_cb.lock().unwrap().push((k, v, r));
        })),
        start_ms,
    );
    s.set(
        "exp".into(),
        "stale".into(),
        Expiry::After(Duration::from_secs(1)),
        |_| {},
    );
    ms.fetch_add(1100, Ordering::AcqRel);

    assert!(s.take("exp").is_none());
    assert_eq!(
        shard_events.lock().unwrap().as_slice(),
        &[("exp".into(), "stale".into(), EvictReason::Expired)]
    );
}

#[test]
fn test_concurrent_close_prevents_orphan_entries() {
    let evicted = Arc::new(AtomicI32::new(0));
    let evicted_cb = Arc::clone(&evicted);
    let c = Arc::new(
        Cache::<i32, i32>::builder()
            .shards(8)
            .default_ttl(Duration::from_secs(60))
            .on_evict(move |_k, _v, _r| {
                evicted_cb.fetch_add(1, Ordering::AcqRel);
            })
            .build(),
    );

    let mut handles = Vec::new();
    for g in 0..8 {
        let cache = Arc::clone(&c);
        handles.push(thread::spawn(move || {
            for i in 0..500 {
                cache.set(g * 1000 + i, i);
            }
        }));
    }

    thread::sleep(Duration::from_millis(1));
    c.close();
    for h in handles {
        h.join().unwrap();
    }

    for (idx, shard) in c.inner.shards.iter().enumerate() {
        let state = shard.state.read().unwrap();
        assert_eq!(
            state.items.len(),
            0,
            "shard {idx} retained {} orphan entries after close",
            state.items.len()
        );
    }
}

#[test]
fn test_real_time_adaptive_early_wakeup_expiration() {
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);

    // Fixed 1s wheel wakes up early in ~50ms via the 5ms bitset sub-wheel.
    let c = Cache::<String, ()>::builder()
        .shards(4)
        .wheel_size(64)
        .on_evict(move |key, (), reason| {
            let _ = tx.lock().unwrap().send((key, reason, Instant::now()));
        })
        .build();

    let start = Instant::now();
    c.with_ttl(Duration::from_millis(50)).set("ack:1".into(), ());

    let (key, reason, fired) = rx
        .recv_timeout(Duration::from_secs(1))
        .expect("expected adaptive early wakeup to expire entry well before 1s");
    assert_eq!(key, "ack:1");
    assert_eq!(reason, EvictReason::Expired);
    let elapsed = fired.duration_since(start);
    assert!(
        elapsed >= Duration::from_millis(45) && elapsed < Duration::from_millis(500),
        "expected sub-second adaptive wakeup around 50ms, got {elapsed:?}"
    );
    assert_eq!(c.len(), 0);
}

#[test]
fn test_sub_millisecond_ttl_rounds_up_to_1ms() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(16)
        .build_with_mock_clock(clock);

    // Sub-millisecond positive TTL rounds up to 1ms rather than expiring immediately.
    c.with_ttl(Duration::from_micros(100)).set("subms".into(), 7);
    assert_eq!(
        c.get_with_ttl("subms"),
        Some((7, Expiry::After(Duration::from_millis(1))))
    );

    driver.sleep(&c, Duration::from_millis(1));
    assert_eq!(c.get("subms"), None);

    // 5ms sub-wheel slot cleans up proactively within 5ms.
    driver.sleep(&c, Duration::from_millis(4));
    assert_eq!(c.len(), 0);
}

#[test]
fn test_same_sub_slot_overwrite_reuses_version() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(16)
        .build_with_mock_clock(clock);

    for i in 0..1000 {
        c.with_ttl(Duration::from_millis(50)).set("fast".into(), i);
    }

    let total_sub_items: usize = {
        let state = c.inner.shards[0].state.read().unwrap();
        state.wheel.sub_slots.iter().map(|slot| slot.len()).sum()
    };
    assert_eq!(total_sub_items, 1);
    assert_eq!(c.get("fast"), Some(999));

    driver.sleep(&c, Duration::from_millis(55));
    assert_eq!(c.get("fast"), None);
    assert_eq!(c.len(), 0);
}

#[test]
fn test_off_lock_overflow_sort_merge_and_clear() {
    let mut w = TimeWheel::<String>::new(10, FIXED_TICK_MS, 1);
    w.add_classified("a".into(), 1, 50_001, 50, ScheduleTier::Overflow);
    w.add_classified("b".into(), 2, 20_001, 20, ScheduleTier::Overflow);
    w.add_classified("c".into(), 3, 40_001, 40, ScheduleTier::Overflow);

    let (mut batch, epoch_gen) = w.take_overflow_for_sort();
    crate::wheel::sort_expire_items_desc(&mut batch);

    // Simulate concurrent Set appending while batch is sorted off-lock.
    w.add_classified("d".into(), 4, 30_001, 30, ScheduleTier::Overflow);
    w.return_sorted_overflow(batch, epoch_gen);

    assert_eq!(w.overflow.len(), 4);
    assert!(
        !w.overflow_sorted,
        "expected overflow_sorted=false when concurrent appends occurred during sort"
    );

    // Simulate Clear() (reset) while another sort batch is in flight.
    let (mut batch2, epoch_gen2) = w.take_overflow_for_sort();
    crate::wheel::sort_expire_items_desc(&mut batch2);
    w.reset(1001);
    w.return_sorted_overflow(batch2, epoch_gen2);
    assert_eq!(
        w.overflow.len(),
        0,
        "expected stale off-lock batch discarded after reset"
    );
}

#[test]
fn test_background_callback_panic_does_not_stop_expiration() {
    for workers in [0, 1] {
        let (tx, rx) = mpsc::channel();
        let c = Cache::builder()
            .shards(1)
            .evict_workers(workers)
            .default_ttl(Duration::from_millis(5))
            .on_evict(move |key, (), reason| {
                tx.send((key, reason)).unwrap();
                if key == 0 {
                    panic!("first expiration");
                }
            })
            .build();

        // Schedule a separate tick after the first callback has started.
        for key in 0..2 {
            c.set(key, ());
            let event = rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(event, (key, EvictReason::Expired));
        }
    }
}

#[test]
fn test_close_continues_after_callback_panic() {
    let (tx, rx) = mpsc::channel();
    let c = Cache::builder()
        .shards(1)
        .default_ttl(NO_TTL)
        .on_evict(move |_, (), reason| {
            tx.send(reason).unwrap();
            panic!("closing entry");
        })
        .build();
    c.set(1, ());
    c.set(2, ());
    drop(c);
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), [EvictReason::Closed; 2]);
}

#[test]
fn test_evict_workers_burst_and_close() {
    for total in [EVICT_WORKER_CHUNK_SIZE, EVICT_WORKER_CHUNK_SIZE + 1, 600] {
        let (clock, ms) = Clock::mock();
        let mut driver = MockDriver::new(&clock, ms);
        let (tx, rx) = mpsc::channel();
        let c = Cache::builder()
            .shards(1)
            .evict_workers(4)
            .default_ttl(Duration::from_millis(40))
            .on_evict(move |key, (), reason| {
                if reason == EvictReason::Expired {
                    tx.send(key).unwrap();
                }
            })
            .build_with_mock_clock(clock);

        for key in 0..total {
            c.set(key, ());
        }
        c.with_ttl(Duration::from_millis(70)).set(total, ());
        driver.sleep(&c, Duration::from_millis(70));

        // Observe the later callback before close can drain expired entries itself.
        let mut keys = Vec::new();
        loop {
            let key = rx.recv_timeout(Duration::from_secs(2)).unwrap();
            keys.push(key);
            if key == total {
                break;
            }
        }
        c.close();
        keys.extend(rx.try_iter());
        keys.sort_unstable();
        assert_eq!(keys, (0..=total).collect::<Vec<_>>());
    }
}

#[test]
fn test_sub_slots_lazily_allocated() {
    // Plain NO_TTL / whole-second cache must not allocate sub_slots eagerly.
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .default_ttl(NO_TTL)
        .build();
    c.set("k".into(), 1);
    c.set("k".into(), 2);
    assert_eq!(c.get("k"), Some(2));
    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(
            state.wheel.sub_slots.is_empty(),
            "expected sub_slots to remain unallocated until a sub-second entry arrives"
        );
    }

    // Adding a sub-second entry lazily allocates sub_slots.
    c.with_ttl(Duration::from_millis(50)).set("sub".into(), 3);
    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(!state.wheel.sub_slots.is_empty());
    }
    c.close();
}

#[test]
fn test_plain_values_drop_outside_shard_lock() {
    struct Probe(Weak<CacheInner<u8, Probe>>, mpsc::Sender<bool>);
    impl Drop for Probe {
        fn drop(&mut self) {
            let inner = self.0.upgrade().unwrap();
            let unlocked = inner.shards[0].state.try_read().is_ok();
            self.1.send(unlocked).unwrap();
        }
    }

    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, ms);
    let (tx, rx) = mpsc::channel();
    let c = Cache::builder().shards(1).build_with_mock_clock(clock);
    let value = || Probe(Arc::downgrade(&c.inner), tx.clone());
    c.with_ttl(NO_TTL).set(0, value());
    c.with_ttl(Duration::from_millis(50)).set(0, value());
    c.with_ttl(Duration::from_secs(1)).set(1, value());
    c.with_ttl(NO_TTL).set(2, value());
    c.delete(&2);
    driver.sleep(&c, Duration::from_secs(1));

    // Replacement, delete, sub-wheel expiration, and whole-second expiration.
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), [true; 4]);
}

#[test]
fn test_lazy_wheel_slots_and_phase_lock() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let expired_at = Arc::new(AtomicU64::new(0));
    let expired_cb = Arc::clone(&expired_at);
    let clock_cb = Arc::clone(&ms);

    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(5)
        .on_evict(move |_k, _v, reason| {
            if reason == EvictReason::Expired {
                expired_cb.store(clock_cb.load(Ordering::Acquire), Ordering::Release);
            }
        })
        .build_with_mock_clock(clock);

    // 1. Pure NO_TTL shard: wheel.slots stays unallocated and has_timed stays false.
    c.with_ttl(NO_TTL).set("forever".into(), 1);
    {
        let shard = &c.inner.shards[0];
        let state = shard.state.read().unwrap();
        assert!(
            state.wheel.slots.is_empty(),
            "expected slots to stay unallocated for NO_TTL-only shard"
        );
        assert!(
            !shard.has_timed.load(Ordering::Acquire),
            "expected has_timed=false for NO_TTL-only shard"
        );
    }

    // Advance 2.5s (mid-second offset) while idle, then schedule a 1200ms entry.
    // Phase-locked sync_tick must keep 1s buckets aligned to the scheduler so
    // expiration lands within <= 5ms of 3700ms (not delayed to 4000ms).
    driver.sleep(&c, Duration::from_millis(2500));

    c.with_ttl(Duration::from_millis(1200)).set("mid-second".into(), 2);
    {
        let shard = &c.inner.shards[0];
        let state = shard.state.read().unwrap();
        assert_eq!(state.wheel.slots.len(), 5);
        assert!(shard.has_timed.load(Ordering::Acquire));
    }

    driver.sleep(&c, Duration::from_millis(1205));
    assert!(!c.has("mid-second"));
    let got = expired_at.load(Ordering::Acquire);
    assert!(
        (3700..=3705).contains(&got),
        "mid-second expired at {got}ms, want within [3700, 3705]ms"
    );

    // 2. After clear() at a mid-second offset, has_timed resets to false,
    // main wheel slots are released, and subsequent entries stay accurate.
    c.clear();
    assert!(!c.inner.shards[0].has_timed.load(Ordering::Acquire));
    assert!(
        c.inner.shards[0]
            .state
            .read()
            .unwrap()
            .wheel
            .slots
            .is_empty()
    );

    c.with_ttl(Duration::from_millis(80)).set("sub-only".into(), 3);
    driver.sleep(&c, Duration::from_millis(85));
    assert!(!c.has("sub-only"));

    // 3. Promoting a NO_TTL entry to timed via with_ttl(...).touch after clear()
    // also syncs the phase-locked tick and expires within <= 5ms.
    c.clear();
    driver.sleep(&c, Duration::from_millis(1500));
    c.with_ttl(NO_TTL).set("touched".into(), 4);
    assert!(!c.inner.shards[0].has_timed.load(Ordering::Acquire));
    let touch_base = ms.load(Ordering::Acquire);
    assert!(c.with_ttl(Duration::from_millis(1200)).touch("touched"));
    assert!(c.inner.shards[0].has_timed.load(Ordering::Acquire));

    driver.sleep(&c, Duration::from_millis(1205));
    assert!(!c.has("touched"));
    let got2 = expired_at.load(Ordering::Acquire);
    let want2 = touch_base + 1200;
    assert!(
        got2 >= want2 && got2 <= want2 + 5,
        "touched expired at {got2}ms, want within [{want2}, {}]ms",
        want2 + 5
    );
}

#[test]
fn test_lazy_slots_overflow_promotion() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(4)
        .build_with_mock_clock(clock);

    // Insert only an overflow entry (> 4s): slots stay unallocated until promotion.
    c.with_ttl(Duration::from_secs(7)).set("far".into(), 1);
    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(
            state.wheel.slots.is_empty(),
            "expected slots to stay unallocated when only overflow entries exist"
        );
    }

    // After revolution at 4s, overflow promotes into lazily-allocated slots,
    // and entry expires at 7s.
    driver.sleep(&c, Duration::from_millis(7010));
    assert!(!c.has("far"));
    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert_eq!(state.wheel.slots.len(), 4);
    }
}

#[test]
fn test_nottl_overwrite_and_set_if_lazy_clock() {
    let (clock, ms) = Clock::mock();
    let reasons: Arc<Mutex<Vec<EvictReason>>> = Arc::new(Mutex::new(Vec::new()));
    let reasons_cb = Arc::clone(&reasons);

    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(16)
        .on_evict(move |_k, _v, r| {
            reasons_cb.lock().unwrap().push(r);
        })
        .build_with_mock_clock(clock.clone());

    // Overwrite a live TTL entry with NO_TTL -> Replaced.
    c.with_ttl(Duration::from_secs(5)).set("k".into(), 1);
    c.with_ttl(NO_TTL).set("k".into(), 2);

    // Overwrite a NO_TTL entry with NO_TTL -> Replaced (no clock needed).
    c.with_ttl(NO_TTL).set("k".into(), 3);

    // with_ttl(NO_TTL).set_if(|cur| cur.is_none()) on a live NO_TTL key -> false.
    assert!(!c.with_ttl(NO_TTL).set_if("k".into(), 4, |cur| cur.is_none()));

    // set_if(NO_TTL) & set(NO_TTL) on lazily expired entries directly on a shard -> Expired.
    let start_ms = clock.now_ms();
    let reasons_cb2 = Arc::clone(&reasons);
    let s = Shard::<String, i32>::new(
        clock,
        &Config::default(),
        0,
        Some(Arc::new(move |_k, _v, r| {
            reasons_cb2.lock().unwrap().push(r);
        })),
        start_ms,
    );
    s.set(
        "exp".into(),
        10,
        Expiry::After(Duration::from_secs(1)),
        |_| {},
    );
    ms.fetch_add(1100, Ordering::AcqRel);
    assert!(s.set_if("exp".into(), 20, NO_TTL, |cur| cur.is_none(), |_| {}));

    s.set(
        "exp2".into(),
        30,
        Expiry::After(Duration::from_secs(1)),
        |_| {},
    );
    ms.fetch_add(1100, Ordering::AcqRel);
    s.set("exp2".into(), 40, NO_TTL, |_| {});

    assert_eq!(
        reasons.lock().unwrap().as_slice(),
        &[
            EvictReason::Replaced,
            EvictReason::Replaced,
            EvictReason::Expired,
            EvictReason::Expired,
        ]
    );
}

#[test]
fn test_notify_early_pruning() {
    let (clock, _ms) = Clock::mock();
    let start_ms = clock.now_ms();
    let s = Shard::<String, i32>::new(clock, &Config::default(), 0, None, start_ms);

    let set_capture = |k: &str, v: i32, ttl_ms: u64| {
        let mut fired = None;
        s.set(
            k.into(),
            v,
            Expiry::After(Duration::from_millis(ttl_ms)),
            |fire| fired = Some(fire),
        );
        fired
    };

    // First sub-second insert sets next_early_ms and triggers notify.
    let first = set_capture("a", 1, 100);
    assert!(first.is_some());

    // Later or equal sub-second inserts must be pruned.
    assert!(set_capture("b", 2, 200).is_none());
    assert!(set_capture("c", 3, 100).is_none());

    // Strictly earlier sub-second insert tightens next_early_ms and triggers notify.
    let tighter = set_capture("d", 4, 20);
    assert!(tighter.is_some());
    assert!(tighter.unwrap() < first.unwrap());

    // Subsequent looser insert is pruned again.
    assert!(set_capture("e", 5, 50).is_none());
}

#[test]
fn test_early_wakeup_runs_before_old_value_callback_and_drop() {
    // 1. Overwrite (set), capacity eviction (set), and set_if capacity eviction
    // must all invoke notify BEFORE on_evict.
    let (clock, _ms) = Clock::mock();
    let start_ms = clock.now_ms();
    let order: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let order_cb = Arc::clone(&order);
    let s = Shard::<String, i32>::new(
        clock.clone(),
        &Config::default(),
        1,
        Some(Arc::new(move |_k, _v, reason| {
            let tag = match reason {
                EvictReason::Replaced => "evict:replaced",
                EvictReason::Expired => "evict:expired",
                EvictReason::Capacity => "evict:capacity",
                _ => "evict:other",
            };
            order_cb.lock().unwrap().push(tag);
        })),
        start_ms,
    );

    // 1a. set overwriting NO_TTL with 100ms TTL -> notify before Replaced.
    s.set("k".into(), 1, NO_TTL, |_| {});
    s.set(
        "k".into(),
        2,
        Expiry::After(Duration::from_millis(100)),
        |_| order.lock().unwrap().push("notify"),
    );
    assert_eq!(order.lock().unwrap().as_slice(), &["notify", "evict:replaced"]);
    order.lock().unwrap().clear();

    // 1b. set triggering capacity eviction with tighter 50ms TTL -> notify before Capacity.
    s.set(
        "k2".into(),
        3,
        Expiry::After(Duration::from_millis(50)),
        |_| order.lock().unwrap().push("notify"),
    );
    assert_eq!(order.lock().unwrap().as_slice(), &["notify", "evict:capacity"]);
    order.lock().unwrap().clear();

    // 1c. set_if triggering capacity eviction on a NO_TTL victim with a 20ms TTL
    // -> notify before Capacity.
    s.clear(EvictReason::Deleted);
    order.lock().unwrap().clear();
    s.set("k3".into(), 4, NO_TTL, |_| {});
    assert!(s.set_if(
        "k4".into(),
        5,
        Expiry::After(Duration::from_millis(20)),
        |cur| cur.is_none(),
        |_| order.lock().unwrap().push("notify"),
    ));
    assert_eq!(
        order.lock().unwrap().as_slice(),
        &["notify", "evict:capacity"]
    );

    // 2. Plain cache without on_evict: notify must also run BEFORE old value's Drop.
    struct DropProbe(Arc<Mutex<Vec<&'static str>>>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("drop");
        }
    }

    let drop_order: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let s_plain = Shard::<String, DropProbe>::new(clock, &Config::default(), 0, None, start_ms);
    s_plain.set("p".into(), DropProbe(Arc::clone(&drop_order)), NO_TTL, |_| {});
    s_plain.set(
        "p".into(),
        DropProbe(Arc::clone(&drop_order)),
        Expiry::After(Duration::from_millis(20)),
        |_| drop_order.lock().unwrap().push("notify"),
    );
    assert_eq!(drop_order.lock().unwrap().as_slice(), &["notify", "drop"]);
}

#[test]
fn test_slow_or_panicking_replace_callback_does_not_delay_early_wakeup() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    // 1. Slow Replaced callback (100ms sleep) must not delay the 20ms expiration wakeup.
    {
        let (tx, rx) = mpsc::channel();
        let c = Cache::<String, i32>::builder()
            .shards(1)
            .evict_workers(1)
            .on_evict(move |key, _val, reason| match reason {
                EvictReason::Replaced => thread::sleep(Duration::from_millis(100)),
                EvictReason::Expired => {
                    let _ = tx.send((key, Instant::now()));
                }
                _ => {}
            })
            .build();

        c.with_ttl(NO_TTL).set("k".into(), 1);
        let start = Instant::now();
        // Run the replacing set in another thread so we can measure when Expired fires
        // while Replaced is still sleeping for 100ms.
        let c_ref = &c;
        thread::scope(|scope| {
            scope.spawn(move || {
                c_ref.with_ttl(Duration::from_millis(20)).set("k".into(), 2);
            });
            let (key, fired_at) = rx
                .recv_timeout(Duration::from_millis(500))
                .expect("expected 20ms task to expire without waiting for 100ms Replaced callback");
            assert_eq!(key, "k");
            assert!(
                fired_at.duration_since(start) < Duration::from_millis(90),
                "20ms expiration was delayed by slow Replaced callback: {:?}",
                fired_at.duration_since(start)
            );
        });
    }

    // 2. Panicking Replaced callback (caught by caller) must not lose the early
    // wakeup for either the newly inserted 20ms key or a subsequent 50ms key on the same shard.
    {
        let (tx, rx) = mpsc::channel();
        let c = Cache::<String, i32>::builder()
            .shards(1)
            .evict_workers(1)
            .on_evict(move |key, _val, reason| match reason {
                EvictReason::Replaced => panic!("replaced callback boom"),
                EvictReason::Expired => {
                    let _ = tx.send((key, Instant::now()));
                }
                _ => {}
            })
            .build();

        c.with_ttl(NO_TTL).set("k1".into(), 1);
        let start = Instant::now();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                c.with_ttl(Duration::from_millis(20)).set("k1".into(), 2);
            }))
            .is_err()
        );
        c.with_ttl(Duration::from_millis(50)).set("k2".into(), 3);

        let mut seen = Vec::new();
        for _ in 0..2 {
            let (key, fired_at) = rx
                .recv_timeout(Duration::from_millis(500))
                .expect("expected both 20ms and 50ms keys to expire well before 1s wheel tick");
            let elapsed = fired_at.duration_since(start);
            assert!(
                elapsed < Duration::from_millis(400),
                "key {key} delayed until 1s wheel tick after Replaced panic: {elapsed:?}"
            );
            seen.push(key);
        }
        seen.sort_unstable();
        assert_eq!(seen, vec!["k1".to_string(), "k2".to_string()]);
    }
}

#[test]
fn test_cache_inner_and_shard_128b_isolation() {
    use std::mem::{align_of, offset_of, size_of};

    assert!(align_of::<Shard<usize, usize>>() >= 128);
    assert!(size_of::<Shard<usize, usize>>().is_multiple_of(128));
    assert!(align_of::<WakeupState>() >= 128);
    assert!(size_of::<WakeupState>().is_multiple_of(128));
    assert!(align_of::<CacheInner<usize, usize>>() >= 128);

    let wake_start = offset_of!(CacheInner<usize, usize>, wakeup);
    let wake_end = wake_start + size_of::<WakeupState>();
    assert_eq!(wake_start % 128, 0);

    // Hot read-only fields must not share any 128-byte cache line with `wakeup`.
    for hot_off in [
        offset_of!(CacheInner<usize, usize>, hasher),
        offset_of!(CacheInner<usize, usize>, shards),
        offset_of!(CacheInner<usize, usize>, mask),
        offset_of!(CacheInner<usize, usize>, closed),
    ] {
        assert!(
            hot_off < wake_start || hot_off >= wake_end,
            "hot field at offset {hot_off} overlaps wakeup cache line [{wake_start}, {wake_end})"
        );
    }
}

#[test]
fn test_wheel_to_sub_promotion_updates_flag_and_reuses_sub_slot() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(16)
        .build_with_mock_clock(clock);

    // Lands in 1s wheel slot 1 (bucket 1).
    c.with_ttl(Duration::from_millis(1250)).set("k".into(), 0);
    let ver_before = c.inner.shards[0].state.read().unwrap().items["k"].version;
    assert_ne!(ver_before & (1u64 << 63), 0, "expected IN_WHEEL_FLAG");
    assert_eq!(ver_before & (1u64 << 62), 0);

    // Advance 1s so the 1s wheel promotes "k" into the 5ms sub-wheel.
    driver.sleep(&c, Duration::from_secs(1));
    let ver_promoted = c.inner.shards[0].state.read().unwrap().items["k"].version;
    assert_eq!(ver_promoted & (1u64 << 63), 0, "expected IN_WHEEL_FLAG cleared");
    assert_ne!(
        ver_promoted & (1u64 << 62),
        0,
        "expected IN_SUB_WHEEL_FLAG set after promotion"
    );
    assert_eq!(ver_promoted & !(3u64 << 62), ver_before & !(3u64 << 62));

    // Repeated same-sub-slot overwrites & touches must reuse the promoted slot
    // without growing zombies in sub_slots.
    for i in 1..=100 {
        c.with_ttl(Duration::from_millis(250)).set("k".into(), i);
        assert!(c.with_ttl(Duration::from_millis(250)).touch("k"));
    }
    {
        let state = c.inner.shards[0].state.read().unwrap();
        assert_eq!(state.items["k"].version, ver_promoted);
        let total_sub_items: usize = state.wheel.sub_slots.iter().map(|s| s.len()).sum();
        assert_eq!(total_sub_items, 1, "expected zero zombie buildup after promotion");
    }

    // Entry still expires accurately at 1250ms (<= 5ms error).
    driver.sleep(&c, Duration::from_millis(255));
    assert_eq!(c.get("k"), None);
    assert_eq!(c.len(), 0);
}

#[test]
fn test_overflow_promotion_updates_flags_reuses_slots_and_drops_zombies() {
    // 1. Live overflow entry promoted to 1s wheel gets IN_WHEEL_FLAG and reuses its 1s slot.
    {
        let (clock, ms) = Clock::mock();
        let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
        let c = Cache::<String, i32>::builder()
            .shards(1)
            .wheel_size(4)
            .build_with_mock_clock(clock);

        c.with_ttl(Duration::from_secs(7)).set("far".into(), 0);
        let ver_overflow = c.inner.shards[0].state.read().unwrap().items["far"].version;
        assert_eq!(ver_overflow & (3u64 << 62), 0, "overflow has no tier flags");

        // Advance to revolution at 4s: "far" promotes from overflow into 1s wheel slot.
        driver.sleep(&c, Duration::from_secs(4));
        let ver_wheel = c.inner.shards[0].state.read().unwrap().items["far"].version;
        assert_ne!(
            ver_wheel & (1u64 << 63),
            0,
            "expected IN_WHEEL_FLAG after overflow -> wheel promotion"
        );

        // Overwrite/touch within the same 1s bucket (3s remaining -> bucket 7) reuses slot.
        for i in 1..=50 {
            c.with_ttl(Duration::from_secs(3)).set("far".into(), i);
            assert!(c.with_ttl(Duration::from_secs(3)).touch("far"));
        }
        {
            let state = c.inner.shards[0].state.read().unwrap();
            assert_eq!(state.items["far"].version, ver_wheel);
            let total_wheel_items: usize = state.wheel.slots.iter().map(|s| s.len()).sum();
            assert_eq!(total_wheel_items, 1);
        }

        driver.sleep(&c, Duration::from_millis(3010));
        assert_eq!(c.get("far"), None);
        assert_eq!(c.len(), 0);
    }

    // 2. Deleted/overwritten zombie in overflow is dropped during promote_overflow
    // without allocating 1s wheel slots.
    {
        let (clock, ms) = Clock::mock();
        let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
        let c = Cache::<String, i32>::builder()
            .shards(1)
            .wheel_size(4)
            .build_with_mock_clock(clock);

        c.with_ttl(Duration::from_secs(7)).set("ghost".into(), 1);
        c.delete("ghost");

        driver.sleep(&c, Duration::from_secs(4));
        let state = c.inner.shards[0].state.read().unwrap();
        assert!(state.wheel.overflow.is_empty());
        assert!(
            state.wheel.slots.is_empty(),
            "expected dead overflow zombie not to allocate 1s wheel slots"
        );
    }
}

#[test]
fn test_busy_shard_pre_sorts_overflow_near_revolution() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .wheel_size(20)
        .build_with_mock_clock(clock);

    // Unsorted overflow entries (> 20s).
    c.with_ttl(Duration::from_secs(120)).set("o3".into(), 3);
    c.with_ttl(Duration::from_secs(40)).set("o1".into(), 1);
    c.with_ttl(Duration::from_secs(80)).set("o2".into(), 2);

    // Keep every single 1s tick busy (did_work == true) from t=1..=15s.
    for s in 1..=15 {
        c.with_ttl(Duration::from_secs(s as u64)).set(format!("busy-{s}"), s);
    }

    // Advance into the pre-revolution window (ticks_until_rev <= 10 at t=11s).
    driver.sleep(&c, Duration::from_secs(12));

    let state = c.inner.shards[0].state.read().unwrap();
    assert!(
        state.wheel.overflow_sorted,
        "expected busy shard to pre-sort overflow off-lock inside pre-revolution window"
    );
}

#[test]
fn test_ttl_scope_copy_and_reuse() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let c = Cache::<String, String>::builder()
        .shards(1)
        .default_ttl(Duration::from_secs(60))
        .wheel_size(60)
        .build_with_mock_clock(clock);

    // TtlScope must be Copy even when K and V are non-Copy (String).
    let short = c.with_ttl(Duration::from_secs(2));
    let short_copy = short;
    short.set("a".into(), "1".into());
    assert!(short_copy.set_if("b".into(), "2".into(), |cur| cur.is_none()));
    assert!(short.touch("a"));
    assert!(short_copy.touch_if("b", |v| v == "2"));

    // Default TTL entry survives past 3s while short-scope entries expire.
    c.set("long".into(), "3".into());
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get("a"), None);
    assert_eq!(c.get("b"), None);
    assert_eq!(c.get("long"), Some("3".into()));
}

#[test]
fn test_set_if_semantics_and_off_lock_drop() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Snapshot {
        ver: u64,
        data: &'static str,
    }

    let (clock, ms) = Clock::mock();
    let events: Arc<Mutex<Vec<(String, EvictReason)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let c = Cache::<String, Snapshot>::builder()
        .shards(1)
        .max_entries(2)
        .default_ttl(Duration::from_secs(10))
        .on_evict(move |k, _v, r| {
            events_cb.lock().unwrap().push((k, r));
        })
        .build_with_mock_clock(clock.clone());

    // 1. Update-only predicate (`cur.is_some()`) on absent key returns false without inserting.
    assert!(!c.set_if(
        "k".into(),
        Snapshot { ver: 1, data: "a" },
        |cur| cur.is_some(),
    ));
    assert_eq!(c.len(), 0);

    // 2. Monotonic version guard: insert absent, reject stale version, accept newer version.
    assert!(c.set_if(
        "k".into(),
        Snapshot { ver: 2, data: "v2" },
        |cur| cur.is_none_or(|old| old.ver < 2),
    ));
    assert!(!c.set_if(
        "k".into(),
        Snapshot { ver: 1, data: "v1" },
        |cur| cur.is_none_or(|old| old.ver < 1),
    ));
    assert_eq!(c.get("k"), Some(Snapshot { ver: 2, data: "v2" }));

    assert!(c.set_if(
        "k".into(),
        Snapshot { ver: 3, data: "v3" },
        |cur| cur.is_none_or(|old| old.ver < 3),
    ));
    assert_eq!(c.get("k"), Some(Snapshot { ver: 3, data: "v3" }));
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("k".into(), EvictReason::Replaced)]
    );
    events.lock().unwrap().clear();

    // 3. Lazily-expired entry is presented as `None` to pred; if pred returns false,
    // the stale entry is eagerly removed and fires EvictReason::Expired.
    ms.fetch_add(11_000, Ordering::AcqRel);
    let mut saw_none = false;
    assert!(!c.set_if(
        "k".into(),
        Snapshot { ver: 4, data: "v4" },
        |cur| {
            saw_none = cur.is_none();
            cur.is_some()
        },
    ));
    assert!(saw_none, "expected lazily expired entry presented as None");
    assert_eq!(c.len(), 0);
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("k".into(), EvictReason::Expired)]
    );

    // 4. Rejected value in `set_if` must be dropped OUTSIDE the shard write lock.
    struct DropProbe(Weak<CacheInner<u8, DropProbe>>, mpsc::Sender<bool>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            if let Some(inner) = self.0.upgrade() {
                let _ = self.1.send(inner.shards[0].state.try_read().is_ok());
            }
        }
    }

    let (tx, rx) = mpsc::channel();
    let c2 = Cache::builder()
        .shards(1)
        .default_ttl(NO_TTL)
        .build_with_mock_clock(clock);
    let probe = || DropProbe(Arc::downgrade(&c2.inner), tx.clone());
    // Reject on Vacant -> rejected value drops outside write lock.
    assert!(!c2.set_if(1, probe(), |cur| cur.is_some()));
    // Insert live, then reject on Occupied -> rejected value drops outside write lock.
    c2.set(1, probe());
    assert!(!c2.set_if(1, probe(), |cur| cur.is_none()));
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), [true, true]);
}

#[test]
fn test_touch_if_semantics() {
    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let events: Arc<Mutex<Vec<(String, EvictReason)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let c = Cache::<String, u64>::builder()
        .shards(1)
        .default_ttl(Duration::from_secs(10))
        .wheel_size(60)
        .on_evict(move |k, _v, r| {
            events_cb.lock().unwrap().push((k, r));
        })
        .build_with_mock_clock(clock);

    // 1. Absent key returns false without invoking pred.
    let mut called = false;
    assert!(!c.touch_if("missing", |_| {
        called = true;
        true
    }));
    assert!(!called);

    // 2. Live key with mismatched pred returns false and preserves original TTL.
    c.with_ttl(Duration::from_secs(3)).set("conn".into(), 100);
    driver.sleep(&c, Duration::from_secs(2));
    assert!(!c.touch_if("conn", |&id| id == 999));
    assert_eq!(
        c.get_with_ttl("conn"),
        Some((100, Expiry::After(Duration::from_secs(1))))
    );

    // 3. Live key with matching pred renews TTL.
    assert!(c.touch_if("conn", |&id| id == 100));
    assert_eq!(
        c.get_with_ttl("conn"),
        Some((100, Expiry::After(Duration::from_secs(10))))
    );

    // 4. Conditional delete via with_ttl(Duration::ZERO).touch_if:
    // mismatched pred does NOT delete; matching pred deletes and fires Deleted.
    assert!(!c.with_ttl(Duration::ZERO).touch_if("conn", |&id| id == 999));
    assert!(c.has("conn"));
    assert!(c.with_ttl(Duration::ZERO).touch_if("conn", |&id| id == 100));
    assert!(!c.has("conn"));
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("conn".into(), EvictReason::Deleted)]
    );
    events.lock().unwrap().clear();

    // 5. Lazily-expired key returns false without calling pred and fires Expired.
    c.with_ttl(Duration::from_secs(1)).set("stale".into(), 1);
    ms.fetch_add(1100, Ordering::AcqRel);
    let mut pred_called = false;
    assert!(!c.touch_if("stale", |_| {
        pred_called = true;
        true
    }));
    assert!(!pred_called);
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("stale".into(), EvictReason::Expired)]
    );
}

#[test]
fn test_get_mut_with_semantics() {
    // Non-Clone value to verify zero-copy in-place mutation works without V: Clone.
    struct Counter {
        count: u64,
    }

    let (clock, ms) = Clock::mock();
    let mut driver = MockDriver::new(&clock, Arc::clone(&ms));
    let events: Arc<Mutex<Vec<(String, EvictReason)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let c = Cache::<String, Counter>::builder()
        .shards(1)
        .wheel_size(60)
        .on_evict(move |k, _v, r| {
            events_cb.lock().unwrap().push((k, r));
        })
        .build_with_mock_clock(clock);

    // 1. Absent key -> None without calling f.
    assert_eq!(c.get_mut_with("missing", |v| v.count), None);

    // 2. Live key -> modifies in place, returns R, preserves TTL, does not emit Replaced.
    c.with_ttl(Duration::from_secs(5))
        .set("c1".into(), Counter { count: 10 });
    driver.sleep(&c, Duration::from_secs(2));

    let next = c.get_mut_with("c1", |v| {
        v.count += 5;
        v.count
    });
    assert_eq!(next, Some(15));
    assert_eq!(c.get_with("c1", |v| v.count), Some(15));
    assert!(
        events.lock().unwrap().is_empty(),
        "get_mut_with must not trigger Replaced"
    );

    // Original 5s TTL must still expire at t=5s (3s remaining).
    driver.sleep(&c, Duration::from_secs(3));
    assert_eq!(c.get_with("c1", |v| v.count), None);
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("c1".into(), EvictReason::Expired)]
    );
    events.lock().unwrap().clear();

    // 3. Lazily-expired key -> None without calling f, removes entry and fires Expired.
    c.with_ttl(Duration::from_secs(1))
        .set("c2".into(), Counter { count: 1 });
    ms.fetch_add(1100, Ordering::AcqRel);
    let mut called = false;
    assert_eq!(
        c.get_mut_with("c2", |v| {
            called = true;
            v.count += 1;
            v.count
        }),
        None
    );
    assert!(!called);
    assert_eq!(c.len(), 0);
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[("c2".into(), EvictReason::Expired)]
    );

    // 4. Closed cache -> None.
    c.close();
    assert_eq!(c.get_mut_with("c2", |v| v.count), None);
}
