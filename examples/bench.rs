use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use cachex::Cache;

fn main() {
    let iters: usize = 2_000_000;

    // 1. Single-threaded Set
    {
        let c = Cache::<usize, usize>::builder()
            .shards(32)
            .default_ttl(Duration::from_secs(60))
            .build();
        let start = Instant::now();
        for i in 0..iters {
            c.set(i & 4095, i);
        }
        let elapsed = start.elapsed();
        println!(
            "BenchmarkCacheSet:               {:.2} ns/op ({iters} ops)",
            elapsed.as_nanos() as f64 / iters as f64
        );
    }

    // 2. Single-threaded Get
    {
        let c = Cache::<usize, usize>::builder()
            .shards(32)
            .default_ttl(Duration::from_secs(60))
            .build();
        for i in 0..4096 {
            c.set(i, i);
        }
        let start = Instant::now();
        for i in 0..iters {
            black_box(c.get(&(i & 4095)));
        }
        let elapsed = start.elapsed();
        println!(
            "BenchmarkCacheGet:               {:.2} ns/op ({iters} ops)",
            elapsed.as_nanos() as f64 / iters as f64
        );
    }

    // 3. Parallel Get (spread across keys)
    {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let per_thread = iters / threads;
        let total = per_thread * threads;
        let c = Arc::new(
            Cache::<usize, usize>::builder()
                .shards(32)
                .default_ttl(Duration::from_secs(60))
                .build(),
        );
        for i in 0..4096 {
            c.set(i, i);
        }
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let cache = Arc::clone(&c);
            handles.push(thread::spawn(move || {
                for i in 0..per_thread {
                    black_box(cache.get(&((i + t * 97) & 4095)));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let elapsed = start.elapsed();
        println!(
            "BenchmarkCacheParallelGet-{threads}:    {:.2} ns/op ({total} ops)",
            elapsed.as_nanos() as f64 / total as f64
        );
    }

    // 4. Parallel Hot Key Get
    {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let per_thread = iters / threads;
        let total = per_thread * threads;
        let c = Arc::new(
            Cache::<String, usize>::builder()
                .shards(32)
                .default_ttl(Duration::from_secs(60))
                .build(),
        );
        c.set("group:10086:members".into(), 10_000);
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let cache = Arc::clone(&c);
            handles.push(thread::spawn(move || {
                for _ in 0..per_thread {
                    black_box(cache.get("group:10086:members"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let elapsed = start.elapsed();
        println!(
            "BenchmarkCacheParallelHotKey-{threads}: {:.2} ns/op ({total} ops)",
            elapsed.as_nanos() as f64 / total as f64
        );
    }
}
