//! `cachex` is a lightweight, zero-dependency, generic in-memory TTL cache and
//! keyed delayed-task wheel for Rust.
//!
//! Each [`Cache`] partitions keys across power-of-two shards using `RandomState`
//! hashing, protected by per-shard `std::sync::RwLock` with 128-byte cache-line
//! isolation for scalable concurrent reads and minimal contention. A single
//! adaptive background OS thread drives every shard's 3-tier time wheel
//! (5ms bitset sub-wheel + fixed 1s wheel + off-lock pre-sorted overflow with
//! an in-lock revolution fallback) with zero sorting on the sub-wheel and 1s
//! wheel hot paths. Actual callback latency depends on OS scheduling, lock
//! contention, and callback load.
//!
//! Configure [`CacheBuilder::on_evict`] to receive owned `(key, value, reason)`
//! notifications outside shard locks (with an optional bounded batch worker pool
//! via [`CacheBuilder::evict_workers`]). Even without `on_evict`, values needing
//! destruction are dropped outside shard locks.

mod cache;
mod config;
mod evict;
mod shard;
mod wheel;

pub use cache::{Cache, CacheBuilder, CacheIter, TtlScope};
pub use config::{Expiry, NO_TTL};
pub use evict::EvictReason;

#[cfg(test)]
mod tests;
