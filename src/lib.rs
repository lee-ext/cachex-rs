//! `cachex` is a lightweight, zero-dependency, generic in-memory TTL cache and
//! keyed delayed-task wheel for Rust.
//!
//! Each [`Cache`] partitions keys across power-of-two shards using `RandomState`
//! hashing, protected by per-shard `std::sync::RwLock` with 128-byte cache-line
//! alignment for scalable concurrent reads and minimal contention. A single
//! background OS thread drives every shard's single-layer time wheel and
//! lazily-sorted overflow buffer.
//!
//! Because `Cache` uses synchronous in-memory locks and a single lightweight
//! background thread, it has **zero external dependencies** and works seamlessly
//! in both synchronous Rust applications and async runtimes like Tokio (simply
//! wrap in `Arc<Cache<K, V>>` and call directly without `.await`).

mod cache;
mod config;
mod evict;
mod shard;
mod wheel;

pub use cache::{Cache, CacheBuilder, CacheIter};
pub use config::{Expiry, NO_TTL};
pub use evict::{EvictFunc, EvictReason, Evictable};

#[cfg(test)]
mod tests;
