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
//! Configure [`CacheBuilder::on_evict`] to receive owned `(key, value, reason)`
//! notifications outside shard locks (with an optional bounded batch worker pool
//! via [`CacheBuilder::evict_workers`]). Plain caches without `on_evict` skip
//! all eviction tracking and incur zero callback overhead.

mod cache;
mod config;
mod evict;
mod shard;
mod wheel;

pub use cache::{Cache, CacheBuilder, CacheIter};
pub use config::{Expiry, NO_TTL};
pub use evict::EvictReason;

#[cfg(test)]
mod tests;
