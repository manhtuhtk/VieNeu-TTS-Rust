//! Hand-written FP32 host kernels for the single-token decode steps of the Candle CPU path.
//!
//! Autoregressive decoding multiplies one activation row (`m = 1`) by every weight matrix of
//! the backbone and the acoustic decoder. That is a memory-bound GEMV, and running it through
//! a generic tensor graph (one allocation, one thread-pool dispatch and one `gemm` call per
//! op, effectively single-threaded for `m = 1`) is what made the Candle FP32 path slow.
//! These kernels keep full FP32 math (FMA dot products, no quantization) and only change the
//! summation order compared with `gemm`.

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// Below this many multiply-adds a GEMV is not worth handing to the worker threads.
const PAR_MIN_WORK: usize = 192 * 1024;
/// Work is cut into this many chunks per thread so a late or descheduled worker costs little.
const CHUNKS_PER_THREAD: usize = 2;
/// How long an idle worker keeps polling for the next job before it parks. Decode steps
/// issue a new GEMV every few tens of microseconds, so a short bounded spin avoids a futex
/// round-trip per matrix; once generation stops the workers sleep. `VIENEU_KERNEL_SPIN_US=0`
/// parks immediately.
const DEFAULT_SPIN_US: u64 = 100;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Simd {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    Generic,
}

fn simd_level() -> Simd {
    static LEVEL: OnceLock<Simd> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let no512 = std::env::var_os("VIENEU_NO_AVX512").is_some();
            if !no512 && std::is_x86_feature_detected!("avx512f") {
                return Simd::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return Simd::Avx2Fma;
            }
        }
        Simd::Generic
    })
}

/// Human-readable label for the highest host SIMD path detected at runtime.
pub fn host_simd_label() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        match simd_level() {
            Simd::Avx512 => "AVX-512",
            Simd::Avx2Fma => "AVX2+FMA",
            Simd::Generic => {
                if q8_ssse3() {
                    "SSSE3 (thiếu AVX2+FMA)"
                } else {
                    "Generic scalar (thiếu AVX2/SSSE3)"
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            "ARM NEON + dotprod"
        } else {
            "ARM NEON"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "Generic"
    }
}

/// True on `x86_64` hosts that lack `AVX2 + FMA` (e.g. KVM `kvm64` / `x86-64-v2`),
/// where dense FP32 decode kernels fall back to the scalar generic loop.
pub fn x86_missing_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the host kernels may replace Candle graphs for CPU decode steps (also with the
/// `accelerate` feature: Accelerate only speeds up the batched prefill matmuls, while the
/// per-token GEMVs dominate decode). `VIENEU_HOST_KERNELS=0` forces the
/// pure Candle path.
pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = match std::env::var("VIENEU_HOST_KERNELS").ok().as_deref() {
                Some("0") => false,
                _ => true,
            };
            ENABLED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Overrides [`enabled`] for the whole process (A/B comparisons and parity tests).
pub fn set_enabled(on: bool) {
    ENABLED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

static ENABLED: AtomicU8 = AtomicU8::new(0);

// ── worker pool ─────────────────────────────────────────────────────────────

static THREADS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Forces the number of threads used by the kernels (`0` = automatic). Only effective before
/// the first large GEMV, i.e. call it at start-up (`configure_candle_threads` does).
pub fn set_kernel_threads(threads: usize) {
    THREADS_OVERRIDE.store(threads, Ordering::Relaxed);
}

/// Upper cap for automatic Candle / host-kernel thread sizing when no explicit `--threads`
/// or thread env var is given. Keeps 1–16 vCPU VMs & laptops using all logical CPUs while
/// preventing hybrid 28–32T desktops and 64–128T NUMA servers from oversubscribing tiny GEMVs.
pub const MAX_AUTO_KERNEL_THREADS: usize = 16;

/// Automatic Candle / host-kernel thread count: all usable logical CPUs capped at 16.
pub fn auto_candle_threads() -> usize {
    usable_cpus().min(MAX_AUTO_KERNEL_THREADS).max(1)
}

/// Number of threads (caller included) the kernels split large GEMVs over: an explicit
/// [`set_kernel_threads`] / `VIENEU_KERNEL_THREADS`, else [`auto_candle_threads`] (`usable_cpus().min(16)`):
/// on 2-core / 4-thread cloud VMs one thread per logical CPU was measured up to 1.45x faster
/// than one per physical core, while capping at 16 avoids E-core / NUMA sync overhead on
/// many-core workstations and servers.
pub fn kernel_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let forced = THREADS_OVERRIDE.load(Ordering::Relaxed);
        if forced > 0 {
            return forced;
        }
        if let Some(n) = std::env::var("VIENEU_KERNEL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n > 0)
        {
            return n;
        }
        auto_candle_threads()
    })
}

/// CPUs this process may run on: `available_parallelism()` (affinity and cgroup quota on
/// Linux), additionally capped on Windows by the process affinity mask (`start /affinity`,
/// Task Manager "Set affinity"), which the standard library does not always account for.
pub fn usable_cpus() -> usize {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(windows)]
    {
        if let Some(n) = windows_affinity_cpus() {
            return avail.min(n).max(1);
        }
    }
    avail.max(1)
}

#[cfg(windows)]
fn windows_affinity_cpus() -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessAffinityMask(
            process: isize,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
    }
    let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
    // SAFETY: plain Win32 calls writing two out-parameters we own.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) };
    // A zero mask means the process spans several processor groups (> 64 CPUs).
    (ok != 0 && proc_mask != 0).then(|| proc_mask.count_ones() as usize)
}

const OPEN: u64 = 1 << 31;
const ACTIVE_MASK: u64 = OPEN - 1;

type ChunkFn<'a> = dyn Fn(usize) + Sync + 'a;

struct PoolShared {
    /// `(epoch << 32) | OPEN | active_workers`. Workers may only join (and thereby read
    /// `job`) while `OPEN` is set; the caller clears `OPEN` and waits for `active == 0`
    /// before the borrowed job closure goes out of scope.
    state: AtomicU64,
    job: UnsafeCell<(*const ChunkFn<'static>, usize)>,
    next: AtomicUsize,
    parked: Box<[AtomicBool]>,
    panicked: AtomicBool,
    spin: Duration,
}

// SAFETY: `job` is only written by the single caller holding `Pool::run_lock` while the pool
// is closed with no active worker, and only read by workers that joined the open epoch.
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

impl PoolShared {
    fn claim_chunks(&self, f: &ChunkFn<'_>, n_chunks: usize) {
        loop {
            let c = self.next.fetch_add(1, Ordering::SeqCst);
            if c >= n_chunks {
                break;
            }
            f(c);
        }
    }

    fn worker_loop(&self, idx: usize) {
        IN_KERNEL_WORKER.with(|w| w.set(true));
        let mut done_epoch = u64::MAX;
        let mut idle_since = Instant::now();
        let mut polls = 0u32;
        loop {
            let s = self.state.load(Ordering::SeqCst);
            if s & OPEN != 0 && (s >> 32) != done_epoch {
                if self
                    .state
                    .compare_exchange(s, s + 1, Ordering::SeqCst, Ordering::SeqCst)
                    .is_err()
                {
                    continue;
                }
                // SAFETY: we joined while OPEN, so the caller keeps the closure alive until
                // our `fetch_sub` below.
                let (job, n_chunks) = unsafe { *self.job.get() };
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.claim_chunks(unsafe { &*job }, n_chunks)
                }));
                if run.is_err() {
                    self.panicked.store(true, Ordering::SeqCst);
                }
                self.state.fetch_sub(1, Ordering::SeqCst);
                done_epoch = s >> 32;
                idle_since = Instant::now();
                polls = 0;
                continue;
            }
            std::hint::spin_loop();
            polls = polls.wrapping_add(1);
            if polls % 32 == 0 && idle_since.elapsed() >= self.spin {
                self.parked[idx].store(true, Ordering::SeqCst);
                let s = self.state.load(Ordering::SeqCst);
                if !(s & OPEN != 0 && (s >> 32) != done_epoch) {
                    std::thread::park();
                }
                self.parked[idx].store(false, Ordering::SeqCst);
                idle_since = Instant::now();
            }
        }
    }
}

struct Pool {
    shared: &'static PoolShared,
    workers: Vec<Thread>,
    run_lock: Mutex<()>,
}

thread_local! {
    static IN_KERNEL_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Closes the current epoch and waits until no worker is inside the job any more.
struct CloseGuard<'a>(&'a PoolShared);

impl Drop for CloseGuard<'_> {
    fn drop(&mut self) {
        self.0.state.fetch_and(!OPEN, Ordering::SeqCst);
        let mut spins = 0u32;
        while self.0.state.load(Ordering::SeqCst) & ACTIVE_MASK != 0 {
            spins = spins.saturating_add(1);
            if spins < 4096 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Pool {
    fn global() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n_workers = kernel_threads().saturating_sub(1);
            let spin_us = std::env::var("VIENEU_KERNEL_SPIN_US")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(DEFAULT_SPIN_US);
            let noop: &'static ChunkFn<'static> = &|_| {};
            let shared: &'static PoolShared = Box::leak(Box::new(PoolShared {
                state: AtomicU64::new(0),
                job: UnsafeCell::new((noop as *const _, 0)),
                next: AtomicUsize::new(0),
                parked: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
                panicked: AtomicBool::new(false),
                spin: Duration::from_micros(spin_us),
            }));
            let mut workers = Vec::with_capacity(n_workers);
            for idx in 0..n_workers {
                let spawned = std::thread::Builder::new()
                    .name(format!("vieneu-kernel-{idx}"))
                    .spawn(move || shared.worker_loop(idx));
                match spawned {
                    Ok(handle) => workers.push(handle.thread().clone()),
                    Err(_) => break, // fewer helpers; the caller still does all the work
                }
            }
            Pool {
                shared,
                workers,
                run_lock: Mutex::new(()),
            }
        })
    }

    /// Runs `f(chunk)` for every chunk in `0..n_chunks`, on the caller plus any worker that
    /// shows up in time. Never waits for a sleeping worker: the caller claims chunks itself.
    fn run(&self, n_chunks: usize, f: &ChunkFn<'_>) {
        let serial = || (0..n_chunks).for_each(f);
        if self.workers.is_empty() || n_chunks <= 1 || IN_KERNEL_WORKER.with(|w| w.get()) {
            return serial();
        }
        // A second concurrent caller (e.g. two engines in one server) just runs serially.
        // A poisoned lock (a kernel panicked earlier and the caller caught it) must not
        // silently pin every later GEMV to one thread: the pool state is reset per run.
        let _guard = match self.run_lock.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => {
                self.run_lock.clear_poison();
                p.into_inner()
            }
            Err(std::sync::TryLockError::WouldBlock) => return serial(),
        };
        let sh = self.shared;
        // SAFETY: the pool is closed with no active worker (previous `CloseGuard` waited),
        // and we hold `run_lock`. The lifetime is erased; `CloseGuard` below guarantees no
        // worker touches the closure after this function returns or unwinds.
        unsafe {
            let erased: *const ChunkFn<'static> = std::mem::transmute(f as *const ChunkFn<'_>);
            *sh.job.get() = (erased, n_chunks);
        }
        sh.next.store(0, Ordering::SeqCst);
        // A previous run that unwound on the caller side skipped the check below; drop its
        // stale flag so this job does not report a panic it did not have.
        sh.panicked.store(false, Ordering::SeqCst);
        let epoch = (sh.state.load(Ordering::SeqCst) >> 32).wrapping_add(1) & 0xFFFF_FFFF;
        sh.state.store((epoch << 32) | OPEN, Ordering::SeqCst);
        {
            let _close = CloseGuard(sh);
            for (flag, thread) in sh.parked.iter().zip(&self.workers) {
                if flag.load(Ordering::SeqCst) {
                    thread.unpark();
                }
            }
            sh.claim_chunks(f, n_chunks);
        }
        if sh.panicked.swap(false, Ordering::SeqCst) {
            panic!("vieneu kernel worker panicked");
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: only used to hand disjoint sub-slices of one `&mut [f32]` to the pool chunks.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// SAFETY: `range` must lie inside the original slice and be disjoint from every range
    /// handed out concurrently.
    #[inline]
    unsafe fn slice<'a>(self, range: Range<usize>) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(range.start), range.len()) }
    }
}

/// Splits `0..rows` into contiguous row ranges and runs `f` on each, in parallel when
/// `work` (multiply-adds) is large enough.
pub fn par_rows(rows: usize, work: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
    let threads = kernel_threads();
    if threads <= 1 || work < PAR_MIN_WORK || rows < 2 {
        return f(0..rows);
    }
    let n_chunks = (threads * CHUNKS_PER_THREAD).min(rows);
    Pool::global().run(n_chunks, &|c| f(rows * c / n_chunks..rows * (c + 1) / n_chunks));
}

/// Runs `f(i, row)` over the `cols`-wide rows of `data` in parallel (e.g. row-wise softmax).
pub fn par_rows_mut(data: &mut [f32], cols: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    if cols == 0 {
        return;
    }
    let rows = data.len() / cols;
    let ptr = SendPtr(data.as_mut_ptr());
    par_rows(rows, rows * cols, &|r| {
        // SAFETY: row ranges handed out by `par_rows` are disjoint and inside `data`.
        let block = unsafe { ptr.slice(r.start * cols..r.end * cols) };
        for (i, row) in block.chunks_exact_mut(cols).enumerate() {
            f(r.start + i, row);
        }
    });
}

// ── dot product ─────────────────────────────────────────────────────────────

/// Portable fallback: 4 independent 8-lane accumulators, which LLVM turns into NEON / SSE.
#[inline(always)]
fn dot_generic(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 8;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [[0.0f32; L]; 4];
    let mut ca = a.chunks_exact(4 * L);
    let mut cb = b.chunks_exact(4 * L);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        for k in 0..4 {
            for l in 0..L {
                acc[k][l] += xa[k * L + l] * xb[k * L + l];
            }
        }
    }
    let mut sum = 0.0f32;
    for l in 0..L {
        sum += (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    for (xa, xb) in ca.remainder().iter().zip(cb.remainder()) {
        sum += xa * xb;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    // SAFETY: every load below reads 8 floats starting at an index `<= n - 8`.
    unsafe {
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                s1,
            );
            s2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                s2,
            );
            s3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                s3,
            );
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let q = _mm_add_ps(lo, hi);
        let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
        let mut sum = _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)));
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    // SAFETY: full-width loads stay `<= n - 16`; the tail uses a masked load of `n - i` lanes.
    unsafe {
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut s2 = _mm512_setzero_ps();
        let mut s3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 64 <= n {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s0);
            s1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(pa.add(i + 16)),
                _mm512_loadu_ps(pb.add(i + 16)),
                s1,
            );
            s2 = _mm512_fmadd_ps(
                _mm512_loadu_ps(pa.add(i + 32)),
                _mm512_loadu_ps(pb.add(i + 32)),
                s2,
            );
            s3 = _mm512_fmadd_ps(
                _mm512_loadu_ps(pa.add(i + 48)),
                _mm512_loadu_ps(pb.add(i + 48)),
                s3,
            );
            i += 64;
        }
        while i + 16 <= n {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s0);
            i += 16;
        }
        if i < n {
            let mask: __mmask16 = (1u16 << (n - i)) - 1;
            s1 = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(mask, pa.add(i)),
                _mm512_maskz_loadu_ps(mask, pb.add(i)),
                s1,
            );
        }
        _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)))
    }
}

/// FP32 dot product of `a` and `b` (over the shorter length).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    match simd_level() {
        // SAFETY: the level is only selected after runtime detection of the features.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => unsafe { dot_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2Fma => unsafe { dot_avx2(a, b) },
        Simd::Generic => dot_generic(a, b),
    }
}

// ── out = Σ_j p[j] * rows[j] ────────────────────────────────────────────────

#[inline(always)]
fn weighted_rows_sum_generic(p: &[f32], rows: &[f32], stride: usize, cols: usize, out: &mut [f32]) {
    out[..cols].fill(0.0);
    for (j, pj) in p.iter().enumerate() {
        let row = &rows[j * stride..j * stride + cols];
        for (o, v) in out.iter_mut().zip(row) {
            *o += pj * v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_rows_sum_avx2(p: &[f32], rows: &[f32], stride: usize, cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = p.len();
    let (pp, rp, op) = (p.as_ptr(), rows.as_ptr(), out.as_mut_ptr());
    let mut c = 0usize;
    // SAFETY: caller checked that row `j < n` spans `rows[j * stride..j * stride + cols]`
    // and `out.len() >= cols`; every load reads 8 floats at column `<= cols - 8`.
    unsafe {
        // 32 columns per pass; even / odd rows use separate accumulators (8 FMA chains).
        while c + 32 <= cols {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut b2 = _mm256_setzero_ps();
            let mut b3 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 2 <= n {
                let (r0, r1) = (rp.add(j * stride + c), rp.add((j + 1) * stride + c));
                let (p0, p1) = (_mm256_set1_ps(*pp.add(j)), _mm256_set1_ps(*pp.add(j + 1)));
                a0 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0), a0);
                b0 = _mm256_fmadd_ps(p1, _mm256_loadu_ps(r1), b0);
                a1 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(8)), a1);
                b1 = _mm256_fmadd_ps(p1, _mm256_loadu_ps(r1.add(8)), b1);
                a2 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(16)), a2);
                b2 = _mm256_fmadd_ps(p1, _mm256_loadu_ps(r1.add(16)), b2);
                a3 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(24)), a3);
                b3 = _mm256_fmadd_ps(p1, _mm256_loadu_ps(r1.add(24)), b3);
                j += 2;
            }
            if j < n {
                let r0 = rp.add(j * stride + c);
                let p0 = _mm256_set1_ps(*pp.add(j));
                a0 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0), a0);
                a1 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(8)), a1);
                a2 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(16)), a2);
                a3 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(r0.add(24)), a3);
            }
            _mm256_storeu_ps(op.add(c), _mm256_add_ps(a0, b0));
            _mm256_storeu_ps(op.add(c).add(8), _mm256_add_ps(a1, b1));
            _mm256_storeu_ps(op.add(c).add(16), _mm256_add_ps(a2, b2));
            _mm256_storeu_ps(op.add(c).add(24), _mm256_add_ps(a3, b3));
            c += 32;
        }
        while c + 8 <= cols {
            let mut a0 = _mm256_setzero_ps();
            for j in 0..n {
                let p0 = _mm256_set1_ps(*pp.add(j));
                a0 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(rp.add(j * stride + c)), a0);
            }
            _mm256_storeu_ps(op.add(c), a0);
            c += 8;
        }
    }
    for d in c..cols {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += p[j] * rows[j * stride + d];
        }
        out[d] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weighted_rows_sum_avx512(p: &[f32], rows: &[f32], stride: usize, cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = p.len();
    let (pp, rp, op) = (p.as_ptr(), rows.as_ptr(), out.as_mut_ptr());
    let mut c = 0usize;
    // SAFETY: caller checked that row `j < n` spans `rows[j * stride..j * stride + cols]`
    // and `out.len() >= cols`; every load reads 16 floats at column `<= cols - 16`.
    unsafe {
        // 64 columns per pass; even / odd rows use separate accumulators (8 FMA chains).
        while c + 64 <= cols {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut b0 = _mm512_setzero_ps();
            let mut b1 = _mm512_setzero_ps();
            let mut b2 = _mm512_setzero_ps();
            let mut b3 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 2 <= n {
                let (r0, r1) = (rp.add(j * stride + c), rp.add((j + 1) * stride + c));
                let (p0, p1) = (_mm512_set1_ps(*pp.add(j)), _mm512_set1_ps(*pp.add(j + 1)));
                a0 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0), a0);
                b0 = _mm512_fmadd_ps(p1, _mm512_loadu_ps(r1), b0);
                a1 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(16)), a1);
                b1 = _mm512_fmadd_ps(p1, _mm512_loadu_ps(r1.add(16)), b1);
                a2 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(32)), a2);
                b2 = _mm512_fmadd_ps(p1, _mm512_loadu_ps(r1.add(32)), b2);
                a3 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(48)), a3);
                b3 = _mm512_fmadd_ps(p1, _mm512_loadu_ps(r1.add(48)), b3);
                j += 2;
            }
            if j < n {
                let r0 = rp.add(j * stride + c);
                let p0 = _mm512_set1_ps(*pp.add(j));
                a0 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0), a0);
                a1 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(16)), a1);
                a2 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(32)), a2);
                a3 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(r0.add(48)), a3);
            }
            _mm512_storeu_ps(op.add(c), _mm512_add_ps(a0, b0));
            _mm512_storeu_ps(op.add(c).add(16), _mm512_add_ps(a1, b1));
            _mm512_storeu_ps(op.add(c).add(32), _mm512_add_ps(a2, b2));
            _mm512_storeu_ps(op.add(c).add(48), _mm512_add_ps(a3, b3));
            c += 64;
        }
        while c + 16 <= cols {
            let mut a0 = _mm512_setzero_ps();
            for j in 0..n {
                let p0 = _mm512_set1_ps(*pp.add(j));
                a0 = _mm512_fmadd_ps(p0, _mm512_loadu_ps(rp.add(j * stride + c)), a0);
            }
            _mm512_storeu_ps(op.add(c), a0);
            c += 16;
        }
    }
    for d in c..cols {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += p[j] * rows[j * stride + d];
        }
        out[d] = acc;
    }
}

/// `out[d] = Σ_j p[j] * rows[j * stride + d]` for `d < cols`: a weighted sum of `p.len()`
/// rows that are `cols` wide and `stride` apart. Used both ways round by attention: value
/// mixing (`p` = probabilities, rows = `V`) and scoring against a transposed `K` (`p` = the
/// query, rows = one `K` dimension each), which avoids a horizontal reduction per key.
#[inline]
pub fn weighted_rows_sum_strided(p: &[f32], rows: &[f32], stride: usize, cols: usize, out: &mut [f32]) {
    let n = p.len();
    assert!(
        out.len() >= cols && (n == 0 || rows.len() >= (n - 1) * stride + cols),
        "weighted_rows_sum shape mismatch"
    );
    match simd_level() {
        // SAFETY: features detected at runtime; shapes asserted above.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => unsafe { weighted_rows_sum_avx512(p, rows, stride, cols, out) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2Fma => unsafe { weighted_rows_sum_avx2(p, rows, stride, cols, out) },
        Simd::Generic => weighted_rows_sum_generic(p, rows, stride, cols, out),
    }
}

/// [`weighted_rows_sum_strided`] for contiguous row-major `rows` of shape `[p.len(), cols]`.
#[inline]
pub fn weighted_rows_sum(p: &[f32], rows: &[f32], cols: usize, out: &mut [f32]) {
    weighted_rows_sum_strided(p, rows, cols, cols, out);
}

// ── GEMV ────────────────────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gemv_rows_avx512(w: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(cols)) {
        // SAFETY: caller guarantees avx512f.
        *yv = unsafe { dot_avx512(row, x) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_rows_avx2(w: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(cols)) {
        // SAFETY: caller guarantees avx2 + fma.
        *yv = unsafe { dot_avx2(row, x) };
    }
}

fn gemv_rows_generic(w: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(cols)) {
        *yv = dot_generic(row, x);
    }
}

/// Single-threaded `y = W x` for row-major `w` of shape `[y.len(), x.len()]`.
pub fn gemv_serial(w: &[f32], x: &[f32], y: &mut [f32]) {
    let cols = x.len();
    assert!(cols > 0 && w.len() >= y.len() * cols, "gemv shape mismatch");
    match simd_level() {
        // SAFETY: the level is only selected after runtime detection of the features.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => unsafe { gemv_rows_avx512(w, cols, x, y) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2Fma => unsafe { gemv_rows_avx2(w, cols, x, y) },
        Simd::Generic => gemv_rows_generic(w, cols, x, y),
    }
}

// ── weights: FP32 or GGUF Q8_0 ──────────────────────────────────────────────

/// Elements per GGUF Q8_0 block.
pub const Q8_BLOCK: usize = 32;
/// Bytes per GGUF Q8_0 block: one little-endian f16 scale followed by 32 `i8` values.
pub const Q8_BLOCK_BYTES: usize = 34;

/// A row-major `[rows, cols]` weight matrix as the decode kernels read it.
#[derive(Clone, Copy)]
pub enum W<'a> {
    /// FP32 values.
    F32(&'a [f32]),
    /// Raw GGUF Q8_0 blocks (`cols` must be a multiple of [`Q8_BLOCK`]). Multiplied the way
    /// Candle/GGML do it: the activation row is quantized to Q8_0 once per GEMV and every
    /// block is an integer dot product scaled by `d_w * d_x`, so results match Candle's
    /// `QMatMul` up to the order of the per-block FP32 sums.
    Q8(&'a [u8]),
}

impl<'a> W<'a> {
    fn is_q8(&self) -> bool {
        matches!(self, W::Q8(_))
    }

    /// Number of complete rows of width `cols`.
    pub fn rows(&self, cols: usize) -> usize {
        match self {
            W::F32(w) => w.len() / cols,
            W::Q8(b) => b.len() / (cols / Q8_BLOCK * Q8_BLOCK_BYTES).max(1),
        }
    }

    fn slice_rows(self, r: Range<usize>, cols: usize) -> W<'a> {
        match self {
            W::F32(w) => W::F32(&w[r.start * cols..r.end * cols]),
            W::Q8(b) => {
                let rb = cols / Q8_BLOCK * Q8_BLOCK_BYTES;
                W::Q8(&b[r.start * rb..r.end * rb])
            }
        }
    }
}

/// One GEMV input row, plus its Q8_0 quantization when a Q8_0 weight will read it.
pub struct Act<'a> {
    x: &'a [f32],
    /// Per-block scales (already rounded through f16, as stored by GGML).
    qd: Vec<f32>,
    qs: Vec<i8>,
}

impl<'a> Act<'a> {
    fn new(x: &'a [f32], quantize: bool) -> Self {
        let mut a = Self {
            x,
            qd: Vec::new(),
            qs: Vec::new(),
        };
        if quantize {
            assert!(
                x.len().is_multiple_of(Q8_BLOCK),
                "Q8_0 GEMV: cols không chia hết cho 32"
            );
            let nb = x.len() / Q8_BLOCK;
            a.qd.reserve_exact(nb);
            a.qs.resize(x.len(), 0);
            for (xb, qb) in x
                .chunks_exact(Q8_BLOCK)
                .zip(a.qs.chunks_exact_mut(Q8_BLOCK))
            {
                // quantize_row_q8_0 (GGML / Candle `BlockQ8_0::from_float`).
                let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                a.qd.push(half::f16::from_f32(d).to_f32());
                for (q, v) in qb.iter_mut().zip(xb) {
                    *q = (v * id).round() as i8;
                }
            }
        }
        a
    }
}

#[inline(always)]
fn q8_scale(block: &[u8]) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32()
}

fn q8_rows_generic(w: &[u8], a: &Act, y: &mut [f32]) {
    let nb = a.x.len() / Q8_BLOCK;
    let rb = nb * Q8_BLOCK_BYTES;
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(rb)) {
        let mut sum = 0.0f32;
        for (b, (blk, xq)) in row
            .chunks_exact(Q8_BLOCK_BYTES)
            .zip(a.qs.chunks_exact(Q8_BLOCK))
            .enumerate()
        {
            let mut isum = 0i32;
            for (wq, xv) in blk[2..].iter().zip(xq) {
                isum += (*wq as i8 as i32) * (*xv as i32);
            }
            sum += isum as f32 * (q8_scale(blk) * a.qd[b]);
        }
        *yv = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_rows_avx2(w: &[u8], a: &Act, y: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = a.x.len() / Q8_BLOCK;
    let rb = nb * Q8_BLOCK_BYTES;
    let ones = _mm256_set1_epi16(1);
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(rb)) {
        let rp = row.as_ptr();
        let xp = a.qs.as_ptr();
        // SAFETY: `row` holds `nb` blocks of 34 bytes and `a.qs` `nb * 32` values; every
        // load below stays inside them (unaligned loads).
        unsafe {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut b = 0usize;
            while b < nb {
                let blk = rp.add(b * Q8_BLOCK_BYTES);
                let bits = (blk as *const u16).read_unaligned() as i32;
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
                let d = _mm256_set1_ps(dw * *a.qd.get_unchecked(b));
                let bw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let bx = _mm256_loadu_si256(xp.add(b * Q8_BLOCK) as *const __m256i);
                // |w| * sign(x, w): unsigned x signed pairs for maddubs (no overflow: |q| <= 127).
                let aw = _mm256_sign_epi8(bw, bw);
                let sx = _mm256_sign_epi8(bx, bw);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16));
                if b & 1 == 0 {
                    acc0 = _mm256_fmadd_ps(d, p32, acc0);
                } else {
                    acc1 = _mm256_fmadd_ps(d, p32, acc1);
                }
                b += 1;
            }
            let s = _mm256_add_ps(acc0, acc1);
            let q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
            let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
            *yv = _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)));
        }
    }
}

/// SSSE3 path for x86-64 CPUs/VMs without AVX2 (e.g. KVM `kvm64` / `x86-64-v2` CPU models):
/// the same integer math as [`q8_rows_avx2`] on two 16-byte halves per block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn q8_rows_ssse3(w: &[u8], a: &Act, y: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = a.x.len() / Q8_BLOCK;
    let rb = nb * Q8_BLOCK_BYTES;
    let ones = _mm_set1_epi16(1);
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(rb)) {
        let rp = row.as_ptr();
        let xp = a.qs.as_ptr();
        // SAFETY: `row` holds `nb` blocks of 34 bytes and `a.qs` `nb * 32` values; every
        // load below stays inside them (unaligned loads).
        unsafe {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut b = 0usize;
            while b < nb {
                let blk = rp.add(b * Q8_BLOCK_BYTES);
                let d = q8_scale(std::slice::from_raw_parts(blk, 2)) * *a.qd.get_unchecked(b);
                let xb = xp.add(b * Q8_BLOCK);
                let mut p32 = _mm_setzero_si128();
                for h in 0..2 {
                    let bw = _mm_loadu_si128(blk.add(2 + 16 * h) as *const __m128i);
                    let bx = _mm_loadu_si128(xb.add(16 * h) as *const __m128i);
                    let aw = _mm_sign_epi8(bw, bw);
                    let sx = _mm_sign_epi8(bx, bw);
                    let p16 = _mm_maddubs_epi16(aw, sx);
                    p32 = _mm_add_epi32(p32, _mm_madd_epi16(ones, p16));
                }
                let prod = _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(p32));
                if b & 1 == 0 {
                    acc0 = _mm_add_ps(acc0, prod);
                } else {
                    acc1 = _mm_add_ps(acc1, prod);
                }
                b += 1;
            }
            let q = _mm_add_ps(acc0, acc1);
            let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
            *yv = _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps::<1>(q, q)));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn q8_rows_sdot(w: &[u8], a: &Act, y: &mut [f32]) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: register-only SDOT; the caller enabled `dotprod`.
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }
    let nb = a.x.len() / Q8_BLOCK;
    let rb = nb * Q8_BLOCK_BYTES;
    for (yv, row) in y.iter_mut().zip(w.chunks_exact(rb)) {
        let rp = row.as_ptr();
        let xp = a.qs.as_ptr();
        // SAFETY: loads stay inside `row` (nb * 34 bytes) and `a.qs` (nb * 32 values).
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut b = 0usize;
            while b < nb {
                let blk = rp.add(b * Q8_BLOCK_BYTES);
                let d = q8_scale(std::slice::from_raw_parts(blk, 2)) * *a.qd.get_unchecked(b);
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                let x0 = vld1q_s8(xp.add(b * Q8_BLOCK));
                let x1 = vld1q_s8(xp.add(b * Q8_BLOCK + 16));
                let p = sdot(sdot(vdupq_n_s32(0), w0, x0), w1, x1);
                if b & 1 == 0 {
                    acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p), d);
                } else {
                    acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p), d);
                }
                b += 1;
            }
            *yv = vaddvq_f32(vaddq_f32(acc0, acc1));
        }
    }
}

fn q8_rows(w: &[u8], a: &Act, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if q8_avx2() {
        // SAFETY: avx2 + fma + f16c detected at runtime.
        return unsafe { q8_rows_avx2(w, a, y) };
    }
    #[cfg(target_arch = "x86_64")]
    if q8_ssse3() {
        // SAFETY: ssse3 detected at runtime.
        return unsafe { q8_rows_ssse3(w, a, y) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: dotprod detected at runtime.
        return unsafe { q8_rows_sdot(w, a, y) };
    }
    q8_rows_generic(w, a, y)
}

#[cfg(target_arch = "x86_64")]
fn q8_ssse3() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| std::is_x86_feature_detected!("ssse3"))
}

#[cfg(target_arch = "x86_64")]
fn q8_avx2() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    })
}

/// Single-threaded `y = W x` over the first `y.len()` rows of `w`.
fn rows_w(w: W, a: &Act, y: &mut [f32]) {
    match w {
        W::F32(w) => gemv_serial(w, a.x, y),
        W::Q8(b) => q8_rows(b, a, y),
    }
}

/// Bytes streamed per multiply-add (Q8_0 reads ~1/4 of FP32): scales the parallel cut-off.
fn work(w: &W, rows: usize, cols: usize) -> usize {
    if w.is_q8() {
        rows * cols / 4
    } else {
        rows * cols
    }
}

fn check(w: &W, rows: usize, cols: usize, what: &str) {
    assert!(cols > 0 && w.rows(cols) >= rows, "{what} shape mismatch");
    if w.is_q8() {
        assert!(
            cols.is_multiple_of(Q8_BLOCK),
            "{what}: Q8_0 cols không chia hết cho 32"
        );
    }
}

/// `y = W x` for row-major `w` of shape `[y.len(), x.len()]`, split over the kernel threads
/// when the matrix is large enough to be memory-bound.
pub fn gemv(w: &[f32], x: &[f32], y: &mut [f32]) {
    gemv_w(W::F32(w), x, y)
}

/// [`gemv`] for an FP32 or Q8_0 weight.
pub fn gemv_w(w: W, x: &[f32], y: &mut [f32]) {
    let cols = x.len();
    let rows = y.len();
    check(&w, rows, cols, "gemv");
    let a = Act::new(x, w.is_q8());
    let yp = SendPtr(y.as_mut_ptr());
    par_rows(rows, work(&w, rows, cols), &|r| {
        // SAFETY: disjoint row ranges inside `y`.
        let yc = unsafe { yp.slice(r.clone()) };
        rows_w(w.slice_rows(r, cols), &a, yc);
    });
}

/// Three GEMVs sharing the same input (`q`/`k`/`v` projections) in one parallel region.
pub fn gemv3(ws: [&[f32]; 3], x: &[f32], ys: [&mut [f32]; 3]) {
    gemv3_w([W::F32(ws[0]), W::F32(ws[1]), W::F32(ws[2])], x, ys)
}

/// [`gemv3`] for FP32 or Q8_0 weights.
pub fn gemv3_w(ws: [W; 3], x: &[f32], ys: [&mut [f32]; 3]) {
    let cols = x.len();
    let lens = [ys[0].len(), ys[1].len(), ys[2].len()];
    for (w, n) in ws.iter().zip(lens) {
        check(w, n, cols, "gemv3");
    }
    let a = Act::new(x, ws.iter().any(|w| w.is_q8()));
    let [y0, y1, y2] = ys;
    let ptrs = [
        SendPtr(y0.as_mut_ptr()),
        SendPtr(y1.as_mut_ptr()),
        SendPtr(y2.as_mut_ptr()),
    ];
    let total: usize = lens.iter().sum();
    let total_work: usize = ws.iter().zip(lens).map(|(w, n)| work(w, n, cols)).sum();
    par_rows(total, total_work, &|r| {
        let mut base = 0usize;
        for m in 0..3 {
            let lo = r.start.max(base) - base;
            let hi = r.end.min(base + lens[m]).saturating_sub(base);
            if lo < hi {
                // SAFETY: disjoint row ranges inside output `m`.
                let yc = unsafe { ptrs[m].slice(lo..hi) };
                rows_w(ws[m].slice_rows(lo..hi, cols), &a, yc);
            }
            base += lens[m];
        }
    });
}

#[inline]
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Fused SwiGLU gate: `y[i] = silu(Wg[i]·x) * (Wu[i]·x)`; `scratch` must be `y.len()` long.
pub fn gemv_silu_gate(wg: &[f32], wu: &[f32], x: &[f32], y: &mut [f32], scratch: &mut [f32]) {
    gemv_silu_gate_w(W::F32(wg), W::F32(wu), x, y, scratch)
}

/// [`gemv_silu_gate`] for FP32 or Q8_0 weights.
pub fn gemv_silu_gate_w(wg: W, wu: W, x: &[f32], y: &mut [f32], scratch: &mut [f32]) {
    let cols = x.len();
    let rows = y.len();
    assert!(scratch.len() >= rows, "gemv_silu_gate scratch too small");
    check(&wg, rows, cols, "gemv_silu_gate");
    check(&wu, rows, cols, "gemv_silu_gate");
    let a = Act::new(x, wg.is_q8() || wu.is_q8());
    let (yp, sp) = (SendPtr(y.as_mut_ptr()), SendPtr(scratch.as_mut_ptr()));
    par_rows(rows, work(&wg, rows, cols) + work(&wu, rows, cols), &|r| {
        // SAFETY: disjoint row ranges inside `y` / `scratch`.
        let (yc, sc) = unsafe { (yp.slice(r.clone()), sp.slice(r.clone())) };
        rows_w(wg.slice_rows(r.clone(), cols), &a, sc);
        rows_w(wu.slice_rows(r, cols), &a, yc);
        for (yv, g) in yc.iter_mut().zip(sc.iter()) {
            *yv *= silu(*g);
        }
    });
}

// ── small vector ops ────────────────────────────────────────────────────────

/// `out = x / sqrt(mean(x²) + eps) * weight` (RMSNorm over the whole slice, FP32).
#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let var = dot(x, x) / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for ((o, xv), wv) in out.iter_mut().zip(x).zip(weight) {
        *o = xv * inv * wv;
    }
}

/// In-place softmax (`exp(x - max) / sum`), same formulation as `softmax_last_dim` except
/// that would-be denormal probabilities are flushed to zero.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        // exp(-87) is the last result above f32::MIN_POSITIVE; anything smaller would be a
        // denormal, which cannot change the sum but makes every later FMA on it trap to
        // microcode (sharply peaked attention rows ran ~2x slower).
        let d = *v - max;
        *v = if d < -87.0 { 0.0 } else { d.exp() };
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn dot_ref(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    #[test]
    fn dot_matches_f64_reference_for_all_tail_lengths() {
        let mut seed = 42u64;
        for n in [0usize, 1, 7, 8, 15, 16, 17, 31, 33, 63, 64, 65, 96, 127, 768, 771] {
            let a: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let want = dot_ref(&a, &b);
            let tol = 1e-5 * (1.0 + n as f64).sqrt();
            assert!((dot(&a, &b) as f64 - want).abs() < tol, "dot n={n}");
            assert!((dot_generic(&a, &b) as f64 - want).abs() < tol, "dot_generic n={n}");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                assert!((unsafe { dot_avx2(&a, &b) } as f64 - want).abs() < tol, "avx2 n={n}");
            }
        }
    }

    #[test]
    fn gemv_variants_match_reference() {
        let mut seed = 7u64;
        let (rows, cols) = (1031usize, 320usize); // large enough to take the parallel path
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let w2: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let want: Vec<f64> = w.chunks(cols).map(|r| dot_ref(r, &x)).collect();
        let want2: Vec<f64> = w2.chunks(cols).map(|r| dot_ref(r, &x)).collect();

        let mut y = vec![0.0f32; rows];
        gemv(&w, &x, &mut y);
        for (a, b) in y.iter().zip(&want) {
            assert!((*a as f64 - b).abs() < 1e-4);
        }

        let (mut a, mut b, mut c) = (vec![0.0f32; rows], vec![0.0f32; 5], vec![0.0f32; rows]);
        gemv3([&w, &w2, &w2], &x, [&mut a, &mut b, &mut c]);
        for (v, r) in a.iter().zip(&want) {
            assert!((*v as f64 - r).abs() < 1e-4);
        }
        for (v, r) in b.iter().zip(&want2).chain(c.iter().zip(&want2)) {
            assert!((*v as f64 - r).abs() < 1e-4);
        }

        let mut g = vec![0.0f32; rows];
        let mut scratch = vec![0.0f32; rows];
        gemv_silu_gate(&w, &w2, &x, &mut g, &mut scratch);
        for i in 0..rows {
            let gate = want[i] / (1.0 + (-want[i]).exp());
            assert!((g[i] as f64 - gate * want2[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn q8_kernels_handle_minus_128_weights() {
        // GGUF files from other tools may hold the byte -128; |w| = 128 must stay correct in
        // the maddubs kernels (|w| is the unsigned operand, x carries the sign, |x| <= 127).
        let (rows, cols) = (5usize, 64usize);
        let scale = half::f16::from_f32(0.5).to_bits().to_le_bytes();
        let mut data = Vec::new();
        for r in 0..rows {
            for b in 0..cols / Q8_BLOCK {
                data.extend_from_slice(&scale);
                for k in 0..Q8_BLOCK {
                    let q: i8 = if (r + b + k) % 3 == 0 { -128 } else { 127 - (k as i8) };
                    data.push(q as u8);
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let act = Act::new(&x, true);
        let mut want = vec![0.0f32; rows];
        q8_rows_generic(&data, &act, &mut want);
        let mut got = vec![0.0f32; rows];
        q8_rows(&data, &act, &mut got);
        #[cfg(target_arch = "x86_64")]
        let mut sse = vec![0.0f32; rows];
        #[cfg(target_arch = "x86_64")]
        if q8_ssse3() {
            // SAFETY: ssse3 detected above.
            unsafe { q8_rows_ssse3(&data, &act, &mut sse) };
        } else {
            sse.copy_from_slice(&want);
        }
        for i in 0..rows {
            let tol = 1e-5 * (1.0 + want[i].abs());
            assert!((got[i] - want[i]).abs() < tol, "row {i}: {} vs {}", got[i], want[i]);
            #[cfg(target_arch = "x86_64")]
            assert!((sse[i] - want[i]).abs() < tol, "row {i} ssse3: {} vs {}", sse[i], want[i]);
        }
    }

    #[test]
    fn q8_gemv_matches_candle_qmatmul() {
        use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
        use candle_core::{Device, Module, Tensor};
        let mut seed = 11u64;
        let (rows, cols) = (1029usize, 384usize);
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed) * 3.0).collect();
        let wt = Tensor::from_vec(w, (rows, cols), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&wt, GgmlDType::Q8_0).unwrap();
        let xt = Tensor::from_vec(x.clone(), (1, cols), &Device::Cpu).unwrap();
        let data = qt.data().unwrap().into_owned();
        let want: Vec<f32> = QMatMul::from_qtensor(qt)
            .unwrap()
            .forward(&xt)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let mut y = vec![0.0f32; rows];
        gemv_w(W::Q8(&data), &x, &mut y);
        let mut generic = vec![0.0f32; rows];
        q8_rows_generic(&data, &Act::new(&x, true), &mut generic);
        #[cfg(target_arch = "x86_64")]
        if q8_ssse3() {
            let mut sse = vec![0.0f32; rows];
            // SAFETY: ssse3 detected above.
            unsafe { q8_rows_ssse3(&data, &Act::new(&x, true), &mut sse) };
            for i in 0..rows {
                assert!((sse[i] - want[i]).abs() < 1e-4 * (1.0 + want[i].abs()), "row {i} ssse3");
            }
        }
        for i in 0..rows {
            let tol = 1e-4 * (1.0 + want[i].abs());
            assert!(
                (y[i] - want[i]).abs() < tol,
                "row {i}: {} vs {}",
                y[i],
                want[i]
            );
            assert!((generic[i] - want[i]).abs() < tol, "row {i} generic");
        }

        // Mixed FP32 / Q8_0 operands in one fused call.
        let wf: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let mut wantf = vec![0.0f32; rows];
        gemv(&wf, &x, &mut wantf);
        let (mut g, mut s) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        gemv_silu_gate_w(W::Q8(&data), W::F32(&wf), &x, &mut g, &mut s);
        for i in 0..rows {
            let e = want[i] / (1.0 + (-want[i]).exp()) * wantf[i];
            assert!((g[i] - e).abs() < 1e-3 * (1.0 + e.abs()), "silu row {i}");
        }
    }

    #[test]
    fn pool_runs_every_chunk_exactly_once_under_repeated_use() {
        let pool = Pool::global();
        for n_chunks in [1usize, 2, 3, 8, 64] {
            for _ in 0..200 {
                let hits: Vec<AtomicUsize> = (0..n_chunks).map(|_| AtomicUsize::new(0)).collect();
                pool.run(n_chunks, &|c| {
                    hits[c].fetch_add(1, Ordering::SeqCst);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::SeqCst) == 1));
            }
        }
        // Rows helper covers the whole buffer.
        let mut data = vec![0.0f32; 1000 * 300];
        par_rows_mut(&mut data, 300, &|i, row| row.fill(i as f32));
        for (i, row) in data.chunks(300).enumerate() {
            assert!(row.iter().all(|v| *v == i as f32));
        }
    }

    #[test]
    fn weighted_rows_sum_matches_reference() {
        let mut seed = 99u64;
        for cols in [1usize, 7, 8, 16, 31, 32, 64, 96, 100, 131] {
            for n in [0usize, 1, 2, 5, 33] {
                for pad in [0usize, 3] {
                    let stride = cols + pad;
                    let p: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
                    let rows: Vec<f32> = (0..n * stride).map(|_| lcg(&mut seed)).collect();
                    let mut out = vec![7.0f32; cols];
                    weighted_rows_sum_strided(&p, &rows, stride, cols, &mut out);
                    let mut gen_out = vec![7.0f32; cols];
                    weighted_rows_sum_generic(&p, &rows, stride, cols, &mut gen_out);
                    for d in 0..cols {
                        let want: f64 =
                            (0..n).map(|j| p[j] as f64 * rows[j * stride + d] as f64).sum();
                        assert!((out[d] as f64 - want).abs() < 1e-4, "cols={cols} n={n}");
                        assert!((gen_out[d] as f64 - want).abs() < 1e-4, "generic cols={cols}");
                    }
                }
            }
        }
    }

    #[test]
    fn rms_norm_and_softmax_match_formulas() {
        let x = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        rms_norm(&x, &[1.0, 2.0], 1e-6, &mut out);
        let rms = (12.5f32 + 1e-6).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 8.0 / rms).abs() < 1e-6);

        let mut p = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut p);
        let z = 1f32.exp() + 2f32.exp() + 3f32.exp();
        assert!((p[2] - 3f32.exp() / z).abs() < 1e-6);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
