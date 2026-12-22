//! Feynman I.9.18 regression, end to end on AxonML, on the CPU.

pub mod checkpoint;
pub mod config;
pub mod data;
pub mod logger;
pub mod metrics;
pub mod model;
pub mod parallel;
pub mod train;

/// Sizes the thread pools and returns the thread count (0 asks for all cores).
///
/// Sets the rayon pool and, for AxonML's `matrixmultiply` backend (capped at 4
/// threads by that library), `MATMUL_NUM_THREADS`. There is no OpenBLAS here.
///
/// Call once, from the main thread, before any other thread exists.
pub fn set_threads(requested: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = if requested == 0 {
        cores
    } else {
        requested.min(cores)
    };
    // SAFETY: the caller guarantees no other thread is reading the environment.
    unsafe { std::env::set_var("MATMUL_NUM_THREADS", threads.to_string()) };
    // Fails only if the pool already exists, which keeps its earlier size.
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
    threads
}
