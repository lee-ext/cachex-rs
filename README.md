# cachex (Rust)

`cachex` is a lightweight, **zero-dependency**, generic in-memory TTL cache and keyed delayed-task wheel for Rust.

## Why No `tokio` Dependency?

`cachex` intentionally uses **zero dependencies** (`std` only) and does **not** depend on `tokio`:

1. **Pure in-memory critical sections**: Shard operations (`get`, `get_with`, `get_mut_with`, `set`, `set_if`, `touch`, `touch_if`, `take`, `delete`) take tens of nanoseconds and never cross `.await` points. Tokio's own documentation explicitly recommends synchronous `std::sync::RwLock` over `tokio::sync::RwLock` for short in-memory locks.
2. **Runtime-agnostic**: `Cache<K, V>` is `Send + Sync` and works identically in synchronous Rust, `tokio`, `axum`, `tonic`, `actix-web`, `smol`, and CLI tools—just wrap in `Arc` and call directly without `.await` overhead.
3. **Single adaptive background OS thread**: One sleeping `std::thread` with `Condvar::wait_timeout` drives every shard on a fixed 1-second wheel tick and wakes early on the exact occupied 5ms sub-wheel slot (`u64::trailing_zeros` in O(1)), avoiding per-shard threads and avoiding `Drop` panics outside an async runtime.
4. **Non-blocking async worker pools**: Eviction callbacks run on the dedicated background thread (or an optional bounded batch worker pool via `.evict_workers(n)`) rather than Tokio's worker pool; to trigger async work from `on_evict`, capture a `tokio::sync::mpsc::UnboundedSender` or `tokio::runtime::Handle` once in the closure passed to `.on_evict(...)`.

## Design

- **Sharded `std::sync::RwLock` + 128B Cache-Line Isolation**: Keys are partitioned across power-of-two shards using `std::hash::RandomState`, with `#[repr(align(128))]` on both each `Shard` and the scheduler wakeup state in `CacheInner` to prevent false sharing on 64B (x86-64) and 128B (Apple Silicon) cache lines. Reads take only a shared read lock; `get_with` supports zero-copy reads without requiring `V: Clone`.
- **Single Adaptive Expiration Driver (Zero Tick Configuration)**: One lightweight background thread drives all shards on a fixed 1-second wheel tick (`1000ms`), skipping write locks on `NO_TTL`-only shards and waking early on the exact occupied 5ms sub-wheel slot (`u64::trailing_zeros` in O(1) + Dekker `SeqCst` wakeup protocol). Actual callback latency depends on OS scheduling, lock contention, and callback load.
- **3-Tier Lazy Time Wheel (Zero Hot-Path Sorting)**:
  - **5ms `sub_slots` bitset wheel (`[0, 1s)`)**: Lazily allocated 201 × 5ms slots + `[u64; 4]` occupancy bitset give O(1) insert, O(1) next-wakeup lookup, same-5ms-slot overwrite dedup (preserved across 1s → 5ms and `overflow` → 5ms promotions), small buffer reuse, and **zero sorting** under sub-second bursts.
  - **Fixed 1s `slots` (`[1s, 1h)`)**: Lazily allocated O(1) floor-indexed wheel slots that release each drained slot's `Vec` buffer immediately (and free the slot array on `clear()` / `close()`). Same-bucket overwrites (including after `overflow` → 1s promotion) reuse the slot entry with zero zombie buildup; fractional-second remainders promote seamlessly into `sub_slots` in O(1). Cross-bucket overwrites / `touch` retain a stale key copy in the old slot until that slot drains.
  - **Pre-sorted `overflow` (`> 1h`)**: Long TTLs append in O(1), are detached and pre-sorted outside the shard lock on idle ticks and in the pre-revolution window (with an in-lock fallback sort only if unsorted entries remain at revolution), drop stale zombies before promoting into lower tiers, and guard merges with `epoch_gen`.
  - Versioned entries (`version: u64`) avoid O(N) removal scans, with automatic overflow zombie compaction and lazy expiration on read.
- **Monotonic Clock**: Expiration timestamps are stored as `Option<NonZeroU64>` millisecond offsets from `Instant::now()` (8 bytes via niche optimization, `None` for `NO_TTL`), immune to wall-clock / NTP jumps. Timed writes and renewals read the clock under the shard write lock so lock-wait time does not consume short TTLs, while `NO_TTL` writes defer clock reads unless needed. `take` and `delete` check deadlines before any overflow compaction.
- **Optional Bounded Capacity**: `.max_entries(n)` gives each shard a quota of `ceil(n / shards)` (approximate global limit, not strict LRU) and inspects the first five entries in map iteration order (expired first, then earliest-expiring, then oldest version) with zero extra memory overhead.
- **Unified Resource Cleanup (`.on_evict`), Off-Lock `Drop`, & `take`**: Register a single `.on_evict(|key, value, reason| ...)` callback on `CacheBuilder` to receive owned `(K, V, EvictReason)` outside shard locks at most once per entry. Foreground mutations (`set`, `delete`, `clear`, `close`) invoke `on_evict` synchronously on the calling thread, while background expirations run on the scheduler thread or an optional bounded batch worker pool via `.evict_workers(n)` (a full queue backpressures the scheduler and workers may complete callbacks out of order). Under unwinding builds, timer and `close()` / `Drop` callbacks isolate panics per entry while ordinary mutations propagate panics. Even without `on_evict`, values requiring destruction (`needs_drop::<V>()`) are dropped outside shard locks. Use `take(&key)` to atomically remove and reclaim ownership without triggering `on_evict`.

## Quick Start

```rust
use std::time::Duration;
use cachex::{Cache, NO_TTL};

fn main() {
    let cache = Cache::<String, String>::builder()
        .shards(32)
        .default_ttl(Duration::from_secs(300))
        .wheel_size(3600)
        .max_entries(100_000)
        .build();

    cache.set("user:42".into(), "alice".into());                               // default TTL (5m)
    cache.with_ttl(Duration::from_secs(30)).set("user:43".into(), "bob".into());
    cache.with_ttl(NO_TTL).set("config:v1".into(), "prod".into());             // never expires
    cache.set_if("msg:1001".into(), "dedup".into(), |cur| cur.is_none());      // atomic insert-if-absent
    cache.touch("user:42");                                                    // renew with default TTL
    cache.touch_if("user:42", |v| v == "alice");                               // atomic conditional renew
    cache.get_mut_with("user:42", |v| v.push_str("!"));                        // zero-copy in-place mutate

    if let Some(name) = cache.get("user:42") {
        println!("hit: {name}");
    }

    for (k, v) in cache.iter() {
        println!("{k} = {v}");
    }

    cache.close(); // also called automatically on Drop
}
```

## Keyed Delayed Tasks (`Cache<K, ()>` / `Cache<K, Payload>` + `.on_evict` + `take`)

Because `cachex` shares a single adaptive timer across a 3-tier sharded time wheel (5ms sub-wheel granularity, zero hot-path sorting, no tick interval to configure), `Cache<K, ()>` (0-byte value) or `Cache<K, Payload>` with `.on_evict(...)` doubles as a lightweight keyed delayed-task scheduler with zero per-task closure allocations:

```rust
use std::time::Duration;
use cachex::{Cache, EvictReason};

let tasks = Cache::<String, ()>::builder()
    .wheel_size(600)   // 10m 1s-slot wheel; longer delays use overflow
    .evict_workers(4)  // optional bounded batch worker pool for burst expirations
    .on_evict(|msg_id, (), reason| {
        if reason == EvictReason::Expired {
            println!("ACK timeout for {msg_id}");
        }
    })
    .build();

// Schedule delayed tasks via a reusable zero-allocation TTL scope.
let ack = tasks.with_ttl(Duration::from_secs(5));
ack.set("ack:msg-1001".into(), ());

// Reschedule / debounce without allocating a new timer.
tasks.with_ttl(Duration::from_secs(10)).touch("ack:msg-1001");

// ACK arrived: cancel silently without invoking on_evict.
tasks.take("ack:msg-1001");
```

> **Warning**: Keep `on_evict` short and **never call `close()` on the same `Cache` from inside `on_evict`**. Avoid synchronous slow or blocking operations (network I/O, RPC, DB writes) inside `on_evict` — push slow work to an async queue / worker thread, and enable `.evict_workers(n)` when thousands of tasks may expire simultaneously.

## Running Tests & Benchmarks

```sh
cargo test
cargo run --release --example bench
```

## License

MIT — see [LICENSE](LICENSE).
