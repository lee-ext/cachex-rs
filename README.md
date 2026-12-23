# cachex (Rust)

`cachex` is a lightweight, **zero-dependency**, generic in-memory TTL cache and keyed delayed-task wheel for Rust, faithfully ported from [lee-ext/cachex](https://github.com/lee-ext/cachex).

## Why No `tokio` Dependency?

`cachex` intentionally uses **zero dependencies** (`std` only) and does **not** depend on `tokio`:

1. **Pure in-memory critical sections**: Shard operations (`get`, `set`, `set_nx`, `touch`, `take`, `delete`) take tens of nanoseconds and never cross `.await` points. Tokio's own documentation explicitly recommends synchronous `std::sync::RwLock` over `tokio::sync::RwLock` for short in-memory locks.
2. **Runtime-agnostic**: `Cache<K, V>` is `Send + Sync` and works identically in synchronous Rust, `tokio`, `axum`, `tonic`, `actix-web`, `smol`, and CLI tools—just wrap in `Arc<Cache<K, V>>` and call directly without `.await` overhead.
3. **Single lightweight background OS thread**: One sleeping `std::thread` with `Condvar::wait_timeout` advances every shard's time wheel (just like Go's single background goroutine), avoiding per-shard threads and avoiding `Drop` panics when dropped outside an async runtime.
4. **Non-blocking async worker pools**: Because eviction callbacks run on the dedicated background thread rather than Tokio's worker pool, they never stall async tasks; if an eviction callback needs to trigger async work, simply send a message over a `tokio::sync::mpsc::UnboundedSender` or call `tokio::runtime::Handle::spawn`.

## Design

- **Sharded `std::sync::RwLock` + 128B Cache-Line Alignment**: Keys are partitioned across power-of-two shards using `std::hash::RandomState`, with `#[repr(align(128))]` per shard to prevent false sharing on both x86-64 (64B) and Apple Silicon (128B) cache lines. Reads take only a shared read lock; `get_with` supports zero-copy reads without requiring `V: Clone`.
- **Single Background Expiration Driver**: One background thread drives all shards' time wheels with drift-free ticking and graceful shutdown on `close()` / `Drop`.
- **Single-Layer Time Wheel + Lazily-Sorted Overflow**:
  - Near-term TTLs (default: within 1 hour across 3600 × 1s slots) go directly into O(1) wheel slots. Same-tick overwrites reuse the existing slot entry with zero zombie buildup.
  - Long TTLs beyond one revolution append to an overflow `Vec` in O(1) and are lazily sorted in **descending** `expire_at` order on revolution, draining promotable/expired entries from the tail.
  - Versioned entries (`version: u64`) avoid O(N) removal scans, with automatic zombie compaction and lazy expiration on read.
- **Monotonic Clock**: Expiration timestamps are stored as `u64` nanosecond offsets from `Instant::now()` (`0` reserved for `NO_TTL`), immune to wall-clock / NTP jumps.
- **Optional Bounded Capacity**: `.max_entries(n)` uses 5-key sampling eviction (expired first, then earliest-expiring, then oldest) with zero extra memory overhead.
- **Compile-Time Resource Cleanup (`EvictCache<K, V>`) & `take`**: Plain `Cache<K, V>` uses zero-sized `NoEvict` (`const ENABLED: bool = false`) so eviction tracking is completely eliminated at compile time. Use `EvictCache<K, V>` (`Cache<K, V, CallEvictable>`) when `V: Evictable` for pure static dispatch to `V::on_evict(reason)` outside shard locks (exactly once per entry). `take(&key)` atomically removes and transfers ownership back without invoking `on_evict`.

## Quick Start

```rust
use std::time::Duration;
use cachex::{Cache, NO_TTL};

fn main() {
    let cache = Cache::<String, String>::builder()
        .shards(32)
        .default_ttl(Duration::from_secs(300))
        .tick_interval(Duration::from_secs(1))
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

```rust
use std::time::Duration;
use cachex::{EvictCache, EvictFunc, EvictReason};

let tasks = EvictCache::<String, EvictFunc>::builder()
    .tick_interval(Duration::from_millis(100))
    .wheel_size(600) // 1m near-term window; longer delays use overflow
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

## Running Tests & Benchmarks

```sh
cargo test
cargo run --release --example bench
```

## License

MIT — see [LICENSE](LICENSE).
