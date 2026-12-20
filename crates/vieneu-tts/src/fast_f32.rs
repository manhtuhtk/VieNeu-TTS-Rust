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

/// Whether the host FP32 kernels may replace Candle graphs on CPU. `VIENEU_HOST_KERNELS=0`
/// forces the pure Candle path; with the `accelerate` feature (Apple BLAS) the kernels are
/// opt-in via `VIENEU_HOST_KERNELS=1`.
pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = match std::env::var("VIENEU_HOST_KERNELS").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => cfg!(not(feature = "accelerate")),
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

/// Number of threads (caller included) the kernels split large GEMVs over: an explicit
/// [`set_kernel_threads`] / `VIENEU_KERNEL_THREADS`, else the CPUs this process may use
/// capped at the physical core count (GEMV is memory-bound, SMT siblings do not help).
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
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        avail.min(num_cpus::get_physical().max(1)).max(1)
    })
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
        let Ok(_guard) = self.run_lock.try_lock() else {
            return serial();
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

/// `y = W x` for row-major `w` of shape `[y.len(), x.len()]`, split over the kernel threads
/// when the matrix is large enough to be memory-bound.
pub fn gemv(w: &[f32], x: &[f32], y: &mut [f32]) {
    let cols = x.len();
    let rows = y.len();
    assert!(cols > 0 && w.len() >= rows * cols, "gemv shape mismatch");
    let yp = SendPtr(y.as_mut_ptr());
    par_rows(rows, rows * cols, &|r| {
        // SAFETY: disjoint row ranges inside `y`.
        let yc = unsafe { yp.slice(r.clone()) };
        gemv_serial(&w[r.start * cols..r.end * cols], x, yc);
    });
}

/// Three GEMVs sharing the same input (`q`/`k`/`v` projections) in one parallel region.
pub fn gemv3(ws: [&[f32]; 3], x: &[f32], ys: [&mut [f32]; 3]) {
    let cols = x.len();
    let lens = [ys[0].len(), ys[1].len(), ys[2].len()];
    for (w, n) in ws.iter().zip(lens) {
        assert!(cols > 0 && w.len() >= n * cols, "gemv3 shape mismatch");
    }
    let [y0, y1, y2] = ys;
    let ptrs = [
        SendPtr(y0.as_mut_ptr()),
        SendPtr(y1.as_mut_ptr()),
        SendPtr(y2.as_mut_ptr()),
    ];
    let total: usize = lens.iter().sum();
    par_rows(total, total * cols, &|r| {
        let mut base = 0usize;
        for m in 0..3 {
            let lo = r.start.max(base) - base;
            let hi = r.end.min(base + lens[m]).saturating_sub(base);
            if lo < hi {
                // SAFETY: disjoint row ranges inside output `m`.
                let yc = unsafe { ptrs[m].slice(lo..hi) };
                gemv_serial(&ws[m][lo * cols..hi * cols], x, yc);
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
    let cols = x.len();
    let rows = y.len();
    assert!(scratch.len() >= rows, "gemv_silu_gate scratch too small");
    assert!(
        cols > 0 && wg.len() >= rows * cols && wu.len() >= rows * cols,
        "gemv_silu_gate shape mismatch"
    );
    let (yp, sp) = (SendPtr(y.as_mut_ptr()), SendPtr(scratch.as_mut_ptr()));
    par_rows(rows, 2 * rows * cols, &|r| {
        // SAFETY: disjoint row ranges inside `y` / `scratch`.
        let (yc, sc) = unsafe { (yp.slice(r.clone()), sp.slice(r.clone())) };
        gemv_serial(&wg[r.start * cols..r.end * cols], x, sc);
        gemv_serial(&wu[r.start * cols..r.end * cols], x, yc);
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
