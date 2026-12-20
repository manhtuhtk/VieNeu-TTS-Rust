//! Tiny opt-in stage profiler for the Candle CPU path.
//!
//! Set `VIENEU_PROFILE=1` to accumulate wall time per stage and print a breakdown to
//! stderr (`vieneu speak` calls [`report`] after synthesis). When the variable is unset
//! every call is a single relaxed atomic load.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Stage {
    SemPrefill = 0,
    SemStep,
    Acoustic,
    Heads,
    Sampling,
    Codec,
}

const N: usize = 6;
const NAMES: [&str; N] = [
    "semantic prefill",
    "semantic step",
    "acoustic decoder",
    "lm heads",
    "sampling",
    "codec decode",
];

static NANOS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CALLS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub fn enabled() -> bool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        AtomicBool::new(std::env::var_os("VIENEU_PROFILE").is_some_and(|v| v != "0" && !v.is_empty()))
    })
    .load(Ordering::Relaxed)
}

pub struct Scope(Option<(Stage, Instant)>);

#[inline]
pub fn scope(stage: Stage) -> Scope {
    Scope(enabled().then(|| (stage, Instant::now())))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((stage, t0)) = self.0.take() {
            NANOS[stage as usize].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[stage as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Prints (and resets) the accumulated per-stage breakdown when profiling is enabled.
pub fn report() {
    if !enabled() {
        return;
    }
    for i in 0..N {
        let ns = NANOS[i].swap(0, Ordering::Relaxed);
        let calls = CALLS[i].swap(0, Ordering::Relaxed);
        if calls > 0 {
            eprintln!(
                "PROF {:<18} {:>8.1} ms  calls={:<6} avg={:.3} ms",
                NAMES[i],
                ns as f64 / 1e6,
                calls,
                ns as f64 / 1e6 / calls as f64
            );
        }
    }
}
