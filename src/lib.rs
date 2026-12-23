//! `cachex` is a lightweight, zero-dependency, generic in-memory TTL cache and
//! keyed delayed-task wheel for Rust.
//!
//! Each [`Cache`] partitions keys across power-of-two shards using `RandomState`
//! hashing, protected by per-shard `std::sync::RwLock` with 128-byte cache-line
//! alignment for scalable concurrent reads and minimal contention. A single
//! adaptive background OS thread drives every shard's 3-tier time wheel
//! (5ms bitset sub-wheel + fixed 1s wheel + off-lock pre-sorted overflow) with
//! `<= 5ms` precision and zero in-lock sorting on the hot paths.
//!
//! Plain [`Cache<K, V>`] uses zero-sized [`NoEvict`] with compile-time dead-code
//! elimination for zero eviction-hook overhead. Use [`EvictCache<K, V>`] when
//! `V: Evictable` for pure static dispatch to [`Evictable::on_evict`], with an
//! optional bounded batch worker pool via [`CacheBuilder::evict_workers`].

mod cache;
mod config;
mod evict;
mod shard;
mod wheel;

pub use cache::{Cache, CacheBuilder, CacheIter, EvictCache};
pub use config::{Expiry, NO_TTL};
pub use evict::{CallEvictable, EvictFunc, EvictPolicy, EvictReason, Evictable, NoEvict};

#[cfg(test)]
mod tests;
