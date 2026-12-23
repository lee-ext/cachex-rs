# cachex (Rust)

`cachex` is a lightweight, **zero-dependency**, generic in-memory TTL cache and keyed delayed-task wheel for Rust, faithfully ported from [lee-ext/cachex](https://github.com/lee-ext/cachex).

## Why No `tokio` Dependency?

`cachex` intentionally uses **zero dependencies** (`std` only) and does **not** depend on `tokio`:

1. **Pure in-memory critical sections**: Shard operations (`get`, `set`, `set_nx`, `touch`, `take`, `delete`) take tens of nanoseconds and never cross `.await` points. Tokio's own documentation explicitly recommends synchronous `std::sync::RwLock` over `tokio::sync::RwLock` for short in-memory locks.
2. **Runtime-agnostic**: `Cache<K, V>` and `EvictCache<K, V>` are `Send + Sync` and work identically in synchronous Rust, `tokio`, `axum`, `tonic`, `actix-web`, `smol`, and CLI tools—just wrap in `Arc` and call directly without `.await` overhead.
3. **Single adaptive background OS thread**: One sleeping `std::thread` with `Condvar::wait_timeout` drives every shard on a fixed 1-second wheel tick and wakes early on the exact occupied 5ms sub-wheel slot (`u64::trailing_zeros` in O(1)), avoiding per-shard threads and avoiding `Drop` panics outside an async runtime.
4. **Non-blocking async worker pools**: Eviction callbacks run on the dedicated background thread (or an optional bounded batch worker pool via `.evict_workers(n)`) rather than Tokio's worker pool; to trigger async work from `on_evict`, simply send a message over a `tokio::sync::mpsc::UnboundedSender` or call `tokio::runtime::Handle::spawn`.

## Design

- **Sharded `std::sync::RwLock` + 128B Cache-Line Alignment**: Keys are partitioned across power-of-two shards using `std::hash::RandomState`, with `#[repr(align(128))]` per shard to prevent false sharing on both x86-64 (64B) and Apple Silicon (128B) cache lines. Reads take only a shared read lock; `get_with` supports zero-copy reads without requiring `V: Clone`.
- **Single Adaptive Expiration Driver (Zero Tick Configuration, `<= 5ms` Precision)**: Only one lightweight background thread drives all shards on a fixed 1-second wheel tick (`1000ms`), waking early on the exact occupied 5ms sub-wheel slot (`u64::trailing_zeros` in O(1) + Dekker `SeqCst` wakeup protocol) so callers never configure a scan interval while keeping expiration error within `<= 5ms`.
- **Zero In-Lock Sorting (3-Tier Architecture)**:
  - **5ms `sub_slots` bitset wheel (`[0, 1s)`)**: 201 × 5ms slots + `[u64; 4]` occupancy bitset give O(1) insert, O(1) next-wakeup lookup, same-5ms-slot overwrite dedup, and **zero sorting** under sub-second bursts.
  - **Fixed 1s `slots` (`[1s, 1h)`)**: Medium-term TTLs land directly in O(1) floor-indexed wheel slots. Same-bucket overwrites reuse the slot entry with zero zombie buildup; fractional-second remainders promote seamlessly into `sub_slots` in O(1) when their 1s slot arrives.
  - **Off-lock pre-sorted `overflow` (`> 1h`)**: Long TTLs append in O(1) and are detached during idle ticks, **sorted completely outside the shard lock** (zero read/write lock contention), and merged back before wheel revolution with `epoch_gen` staleness protection.
  - Versioned entries (`version: u64`) avoid O(N) removal scans, with automatic zombie compaction and lazy expiration on read.
- **Monotonic Clock**: Expiration timestamps are stored as `Option<NonZeroU64>` millisecond offsets from `Instant::now()` (8 bytes via niche optimization, `None` for `NO_TTL`), immune to wall-clock / NTP jumps.
- **Optional Bounded Capacity**: `.max_entries(n)` uses 5-key sampling eviction (expired first, then earliest-expiring, then oldest) with zero extra memory overhead.
- **Compile-Time Resource Cleanup (`EvictCache<K, V>`) & `take`**: Plain `Cache<K, V>` uses zero-sized `NoEvict` (`const ENABLED: bool = false`) so eviction tracking is completely eliminated at compile time. Use `EvictCache<K, V>` (`Cache<K, V, CallEvictable>`) when `V: Evictable` for pure static dispatch to `V::on_evict(reason)` outside shard locks (exactly once per entry), with an optional bounded batch worker pool via `.evict_workers(n)` for burst expirations. `take(&key)` atomically removes and transfers ownership back without invoking `on_evict`.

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

    cache.set("user:42".into(), "alice".into());                           // default TTL (5m)
    cache.set_with_ttl("user:43".into(), "bob".into(), Duration::from_secs(30));
    cache.set_with_ttl("config:v1".into(), "prod".into(), NO_TTL);         // never expires
    cache.set_nx("msg:1001".into(), "dedup".into());                       // set if absent/expired
    cache.touch("user:42");                                                // renew with default TTL

    if let Some(name) = cache.get("user:42") {
        println!("hit: {name}");
    }

    for (k, v) in cache.iter() {
        println!("{k} = {v}");
    }

    cache.close(); // also called automatically on Drop
}
```

## Keyed Delayed Tasks (`EvictCache` + `EvictFunc` + `take`)

Because `cachex` shares a single adaptive timer across a 3-tier sharded time wheel (`<= 5ms` precision, zero in-lock sorting, no tick interval to configure), `EvictCache<K, EvictFunc>` doubles as a lightweight keyed delayed-task scheduler:

```rust
use std::time::Duration;
use cachex::{EvictCache, EvictFunc, EvictReason};

let tasks = EvictCache::<String, EvictFunc>::builder()
    .wheel_size(600)   // 10m 1s-slot wheel; longer delays use overflow
    .evict_workers(4)  // optional bounded batch worker pool for burst expirations
    .build();

// Schedule a delayed task (e.g., message ACK timeout).
tasks.set_with_ttl(
    "ack:msg-1001".into(),
    EvictFunc::new(|reason| {
        if reason == EvictReason::Expired {
            println!("ACK timeout for msg-1001");
        }
    }),
    Duration::from_secs(5),
);

// Reschedule / debounce without allocating a new timer.
tasks.touch_with_ttl("ack:msg-1001", Duration::from_secs(10));

// ACK arrived: cancel silently without invoking on_evict.
tasks.take("ack:msg-1001");
```

> **Warning**: Avoid synchronous slow or blocking operations (network I/O, RPC, DB writes) inside `on_evict` / `EvictFunc` — push slow work to an async queue / worker thread, and enable `.evict_workers(n)` when thousands of tasks may expire simultaneously.

## Running Tests & Benchmarks

```sh
cargo test
cargo run --release --example bench
```

## License

MIT — see [LICENSE](LICENSE).
