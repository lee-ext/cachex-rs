use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use crate::shard::Clock;
use crate::{
    Cache, CallEvictable, EvictCache, EvictFunc, EvictPolicy, EvictReason, Evictable, Expiry,
    NO_TTL, NoEvict,
};

fn advance_and_tick<K, V, P>(cache: &Cache<K, V, P>, clock_ns: &AtomicU64, delta: Duration)
where
    K: Eq + std::hash::Hash + Clone,
    P: EvictPolicy<V>,
{
    let ns = delta.as_nanos() as u64;
    clock_ns.fetch_add(ns, Ordering::AcqRel);
    cache.tick_now();
}

#[test]
fn test_basic_set_get_delete_clear() {
    let c = Cache::<String, i32>::builder()
        .shards(4)
        .default_ttl(NO_TTL)
        .build();

    assert_eq!(c.get("missing"), None);

    c.set("a".into(), 1);
    c.set_with_ttl("b".into(), 2, Duration::from_secs(60));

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
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .default_ttl(Duration::from_secs(5))
        .tick_interval(Duration::from_secs(1))
        .wheel_size(60)
        .build_with_mock_clock(clock);

    c.set("default".into(), "v1".into());
    c.set_with_ttl("perm".into(), "v2".into(), NO_TTL);
    assert!(c.set_nx("nx".into(), "v3".into()));

    // Touch renews "default" after 3s with another 5s default TTL.
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert!(c.touch("default"));

    // At t=6s: "nx" expired (5s), "default" still alive (renewed at 3s -> 8s), "perm" alive.
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(c.get("nx"), None);
    assert_eq!(c.get("default"), Some("v1".into()));
    assert_eq!(c.get_with_ttl("perm"), Some(("v2".into(), Expiry::Never)));

    // At t=9s: "default" expired, "perm" still alive.
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(c.get("default"), None);
    assert!(c.has("perm"));
}

#[test]
fn test_panic_without_default_ttl() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let c = Cache::<String, i32>::builder().shards(4).build();

    assert!(catch_unwind(AssertUnwindSafe(|| c.set("k".into(), 1))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| c.set_nx("k".into(), 1))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| c.touch("k"))).is_err());
    assert!(
        catch_unwind(|| {
            Cache::<String, i32>::builder()
                .default_ttl(Duration::ZERO)
                .build()
        })
        .is_err()
    );

    // *_with_ttl methods must still work without default_ttl.
    c.set_with_ttl("k".into(), 1, Duration::from_secs(60));
    assert_eq!(c.get("k"), Some(1));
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
fn test_lazy_expiration() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(10))
        .wheel_size(16)
        .build_with_mock_clock(clock);

    c.set_with_ttl("k".into(), "v".into(), Duration::from_millis(500));
    assert_eq!(c.get("k"), Some("v".into()));

    // Advance past TTL without ticking the wheel.
    ns.fetch_add(Duration::from_millis(600).as_nanos() as u64, Ordering::AcqRel);
    assert_eq!(c.get("k"), None);
    assert!(!c.has("k"));
}

#[test]
fn test_time_wheel_proactive_expiration() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(10)
        .build_with_mock_clock(clock);

    c.set_with_ttl("short".into(), 100, Duration::from_secs(3));
    assert_eq!(c.get("short"), Some(100));

    advance_and_tick(&c, &ns, Duration::from_secs(4));
    assert_eq!(c.len(), 0);
    assert_eq!(c.get("short"), None);
}

#[test]
fn test_overflow_lazy_sort_and_promotion() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(60)
        .build_with_mock_clock(clock);

    // Insert long-TTL keys in unsorted order so they land in overflow.
    c.set_with_ttl("week".into(), "7d".into(), Duration::from_secs(7 * 24 * 3600));
    c.set_with_ttl("two_hours".into(), "2h".into(), Duration::from_secs(2 * 3600));
    c.set_with_ttl("ninety_sec".into(), "90s".into(), Duration::from_secs(90));
    c.set_with_ttl("three_min".into(), "3m".into(), Duration::from_secs(180));
    assert_eq!(c.len(), 4);

    // Advance 95s: "ninety_sec" promoted at 60s and expired at 90s.
    advance_and_tick(&c, &ns, Duration::from_secs(95));
    assert_eq!(c.get("ninety_sec"), None);
    assert_eq!(c.get("three_min"), Some("3m".into()));

    // Advance 2 hours.
    advance_and_tick(&c, &ns, Duration::from_secs(2 * 3600));
    assert_eq!(c.get("three_min"), None);
    assert_eq!(c.get("two_hours"), None);
    assert_eq!(c.get("week"), Some("7d".into()));

    // Advance 7 days.
    advance_and_tick(&c, &ns, Duration::from_secs(7 * 24 * 3600));
    assert_eq!(c.len(), 0);
}

#[test]
fn test_overwrite_zombie_does_not_delete_new_value() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(16)
        .build_with_mock_clock(clock);

    c.set_with_ttl("k".into(), "v1".into(), Duration::from_secs(2));
    advance_and_tick(&c, &ns, Duration::from_secs(1));

    // Overwrite with longer TTL before v1 expires.
    c.set_with_ttl("k".into(), "v2".into(), Duration::from_secs(10));

    // Advance past v1's original expiration (2s).
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(c.get("k"), Some("v2".into()));

    // Advance past v2's expiration.
    advance_and_tick(&c, &ns, Duration::from_secs(9));
    assert_eq!(c.get("k"), None);
}

#[test]
fn test_overflow_zombie_compaction() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(10)
        .build_with_mock_clock(clock);

    for i in 0..200 {
        c.set_with_ttl("hot".into(), i, Duration::from_secs(3600));
    }
    assert_eq!(c.get("hot"), Some(199));
    assert_eq!(c.len(), 1);

    advance_and_tick(&c, &ns, Duration::from_secs(3602));
    assert_eq!(c.len(), 0);
}

#[test]
fn test_get_with_ttl() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .default_ttl(NO_TTL)
        .build_with_mock_clock(clock);

    c.set("perm".into(), "forever".into());
    c.set_with_ttl("temp".into(), "ephemeral".into(), Duration::from_secs(10));

    assert_eq!(c.get_with_ttl("perm"), Some(("forever".into(), Expiry::Never)));

    advance_and_tick(&c, &ns, Duration::from_secs(3));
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
            .tick_interval(Duration::from_millis(10))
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
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, i32>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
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

    advance_and_tick(&c, &ns, Duration::from_secs(11));
    assert_eq!(c.get("hot"), None);
}

#[test]
fn test_set_nx() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(10))
        .wheel_size(16)
        .build_with_mock_clock(clock);

    assert!(c.set_nx_with_ttl("msg:1".into(), "first".into(), Duration::from_secs(1)));
    assert!(!c.set_nx_with_ttl("msg:1".into(), "second".into(), Duration::from_secs(1)));
    assert_eq!(c.get("msg:1"), Some("first".into()));

    // After lazy expiration (before wheel tick), set_nx_with_ttl must succeed again.
    ns.fetch_add(Duration::from_millis(1500).as_nanos() as u64, Ordering::AcqRel);
    assert!(c.set_nx_with_ttl("msg:1".into(), "second".into(), Duration::from_secs(5)));
    assert_eq!(c.get("msg:1"), Some("second".into()));
}

#[test]
fn test_touch() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<String, String>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(60)
        .build_with_mock_clock(clock);

    assert!(!c.touch_with_ttl("missing", Duration::from_secs(60)));

    c.set_with_ttl("sess:1".into(), "online".into(), Duration::from_secs(3));
    advance_and_tick(&c, &ns, Duration::from_secs(2));

    // Renew TTL to 10s before original 3s expiration.
    assert!(c.touch_with_ttl("sess:1", Duration::from_secs(10)));
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(c.get("sess:1"), Some("online".into()));

    // Touch with NO_TTL removes expiration.
    assert!(c.touch_with_ttl("sess:1", NO_TTL));
    advance_and_tick(&c, &ns, Duration::from_secs(30));
    assert_eq!(c.get_with_ttl("sess:1"), Some(("online".into(), Expiry::Never)));

    // Touch with Duration::ZERO expires (deletes) the key immediately.
    assert!(c.touch_with_ttl("sess:1", Duration::ZERO));
    assert_eq!(c.get("sess:1"), None);
}

#[test]
fn test_zero_ttl_immediate_expire() {
    let c = Cache::<String, String>::builder().shards(4).build();

    c.set_with_ttl("zero".into(), "v".into(), Duration::ZERO);
    assert!(!c.has("zero"));

    // Overwriting an existing key with zero TTL deletes it immediately.
    c.set_with_ttl("live".into(), "v1".into(), Duration::from_secs(60));
    c.set_with_ttl("live".into(), "v2".into(), Duration::ZERO);
    assert!(!c.has("live"));

    // set_nx_with_ttl with zero TTL does not store and does not delete live key.
    assert!(!c.set_nx_with_ttl("nx-zero".into(), "v".into(), Duration::ZERO));
    c.set_with_ttl("nx-live".into(), "v1".into(), Duration::from_secs(60));
    assert!(!c.set_nx_with_ttl("nx-live".into(), "v2".into(), Duration::ZERO));
    assert_eq!(c.get("nx-live"), Some("v1".into()));
}

#[test]
fn test_overflow_shrink_on_empty() {
    let (clock, ns) = Clock::mock();
    let c = Cache::<i32, i32>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(10)
        .default_ttl(Duration::from_secs(60))
        .build_with_mock_clock(clock);

    for i in 0..5000 {
        c.set(i, i);
    }

    advance_and_tick(&c, &ns, Duration::from_secs(70));

    let state = c.inner.shards[0].state.read().unwrap();
    assert_eq!(state.wheel.overflow.len(), 0);
    assert_eq!(state.wheel.overflow.capacity(), 0);
}

#[derive(Clone)]
struct TrackedResource {
    calls: Arc<AtomicI32>,
    reason: Arc<AtomicI32>,
}

impl TrackedResource {
    fn new() -> Self {
        Self {
            calls: Arc::new(AtomicI32::new(0)),
            reason: Arc::new(AtomicI32::new(0)),
        }
    }

    fn calls(&self) -> i32 {
        self.calls.load(Ordering::Acquire)
    }

    fn reason(&self) -> i32 {
        self.reason.load(Ordering::Acquire)
    }
}

impl Evictable for TrackedResource {
    fn on_evict(self, reason: EvictReason) {
        self.calls.fetch_add(1, Ordering::AcqRel);
        self.reason.store(reason as i32, Ordering::Release);
    }
}

#[test]
fn test_evictable_reasons() {
    let (clock, ns) = Clock::mock();
    let c = EvictCache::<String, TrackedResource>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(60)
        .max_entries(3)
        .build_with_mock_clock(clock);

    let r_replaced = TrackedResource::new();
    let r_deleted = TrackedResource::new();
    let r_expired = TrackedResource::new();
    let r_closed = TrackedResource::new();

    // 1. Replaced
    c.set_with_ttl("k1".into(), r_replaced.clone(), Duration::from_secs(60));
    c.set_with_ttl("k1".into(), r_deleted.clone(), Duration::from_secs(60));
    assert_eq!(r_replaced.calls(), 1);
    assert_eq!(r_replaced.reason(), EvictReason::Replaced as i32);

    // 2. Deleted
    c.delete("k1");
    assert_eq!(r_deleted.calls(), 1);
    assert_eq!(r_deleted.reason(), EvictReason::Deleted as i32);

    // 3. Expired (proactive wheel tick)
    c.set_with_ttl("exp".into(), r_expired.clone(), Duration::from_secs(2));
    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(r_expired.calls(), 1);
    assert_eq!(r_expired.reason(), EvictReason::Expired as i32);

    // 4. Capacity (max_entries = 3)
    let cap_items: Vec<TrackedResource> = (0..4).map(|_| TrackedResource::new()).collect();
    for (idx, item) in cap_items.iter().enumerate() {
        c.set_with_ttl(format!("c{idx}"), item.clone(), Duration::from_secs(60));
    }
    let cap_evicted = cap_items
        .iter()
        .filter(|i| i.calls() == 1 && i.reason() == EvictReason::Capacity as i32)
        .count();
    assert_eq!(cap_evicted, 1);

    // 5. Closed
    c.clear();
    c.set_with_ttl("stay".into(), r_closed.clone(), NO_TTL);
    c.close();
    assert_eq!(r_closed.calls(), 1);
    assert_eq!(r_closed.reason(), EvictReason::Closed as i32);

    // Calling close again must not double-evict.
    c.close();
    assert_eq!(r_closed.calls(), 1);
}

#[test]
fn test_evictable_reentrant_no_deadlock() {
    let (clock, ns) = Clock::mock();
    let calls = Arc::new(AtomicI32::new(0));
    let c = Arc::new(
        EvictCache::<String, EvictFunc>::builder()
            .shards(1)
            .tick_interval(Duration::from_secs(1))
            .wheel_size(16)
            .build_with_mock_clock(clock),
    );

    let c2 = Arc::clone(&c);
    let calls2 = Arc::clone(&calls);
    c.set_with_ttl(
        "k".into(),
        EvictFunc::new(move |_reason| {
            calls2.fetch_add(1, Ordering::AcqRel);
            // Re-enter Cache methods from inside on_evict; must never deadlock.
            let _ = c2.len();
            let _ = c2.has("other");
            c2.set_with_ttl("reborn".into(), EvictFunc::noop(), Duration::from_secs(60));
        }),
        Duration::from_secs(2),
    );

    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(c.has("reborn"));
}

#[test]
fn test_evict_func_with_mpsc_sender() {
    let (clock, ns) = Clock::mock();
    let c = EvictCache::<String, EvictFunc>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(1))
        .wheel_size(16)
        .default_ttl(Duration::from_secs(2))
        .build_with_mock_clock(clock);

    // Verify Send + !Sync types like mpsc::Sender can be captured in EvictFunc.
    let (tx, rx) = std::sync::mpsc::channel();
    c.set(
        "fn".into(),
        EvictFunc::new(move |reason| {
            let _ = tx.send(reason);
        }),
    );
    c.set("noop".into(), EvictFunc::noop());

    advance_and_tick(&c, &ns, Duration::from_secs(3));
    assert_eq!(rx.try_recv(), Ok(EvictReason::Expired));
}

#[test]
fn test_take_transfers_ownership_without_on_evict() {
    let (clock, ns) = Clock::mock();
    let c = EvictCache::<String, TrackedResource>::builder()
        .shards(1)
        .tick_interval(Duration::from_secs(10))
        .wheel_size(16)
        .build_with_mock_clock(clock);

    let live = TrackedResource::new();
    c.set_with_ttl("live".into(), live.clone(), Duration::from_secs(60));

    let got = c.take("live");
    assert!(got.is_some());
    assert_eq!(live.calls(), 0);
    assert!(!c.has("live"));
    assert!(c.take("live").is_none());

    // Take on a lazily expired entry returns None and fires EvictReason::Expired once.
    let expired = TrackedResource::new();
    c.set_with_ttl("exp".into(), expired.clone(), Duration::from_secs(1));
    ns.fetch_add(Duration::from_secs(2).as_nanos() as u64, Ordering::AcqRel);

    assert!(c.take("exp").is_none());
    assert_eq!(expired.calls(), 1);
    assert_eq!(expired.reason(), EvictReason::Expired as i32);
}

#[test]
fn test_concurrent_close_prevents_orphan_entries() {
    let c = Arc::new(
        EvictCache::<i32, TrackedResource>::builder()
            .shards(8)
            .tick_interval(Duration::from_millis(5))
            .default_ttl(Duration::from_secs(60))
            .build(),
    );

    let mut handles = Vec::new();
    for g in 0..8 {
        let cache = Arc::clone(&c);
        handles.push(thread::spawn(move || {
            for i in 0..500 {
                cache.set(g * 1000 + i, TrackedResource::new());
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
fn test_real_time_background_ticker_expiration() {
    let (tx, rx) = std::sync::mpsc::channel();
    let c = EvictCache::<String, EvictFunc>::builder()
        .shards(4)
        .tick_interval(Duration::from_millis(20))
        .wheel_size(64)
        .build();

    c.set_with_ttl(
        "ack:1".into(),
        EvictFunc::new(move |reason| {
            let _ = tx.send(reason);
        }),
        Duration::from_millis(50),
    );

    let reason = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("expected background ticker to expire entry");
    assert_eq!(reason, EvictReason::Expired);
    assert_eq!(c.len(), 0);
}

#[test]
fn test_plain_cache_does_not_invoke_evictable_and_policies_are_zst() {
    assert_eq!(std::mem::size_of::<NoEvict>(), 0);
    assert_eq!(std::mem::size_of::<CallEvictable>(), 0);

    let c = Cache::<String, TrackedResource>::builder()
        .shards(4)
        .default_ttl(NO_TTL)
        .build();

    let res = TrackedResource::new();
    c.set("k".into(), res.clone());
    c.delete("k");
    c.close();

    assert_eq!(res.calls(), 0);
}
