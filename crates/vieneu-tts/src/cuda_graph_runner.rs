//! Single-threaded CUDA Graph capture and replay cache for fixed-shape batched decode steps.
//!
//! Each graph key (typically batch bucket size `B in {1, 2, 4, 8, 16, 32, 64}`) captures one
//! complete zero-allocation, zero-HtoD, zero-D2H step on the engine worker thread's dedicated
//! `CudaStream`. If driver support is absent (`!has_async_alloc()`) or capture/launch fails for
//! any reason, the cache permanently latches `failed_once` and transparently falls back to
//! Device-Resident Batched Eager execution.

use candle_core::Device;

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{CudaGraph, sys};
#[cfg(feature = "cuda")]
use std::collections::HashMap;

#[cfg(feature = "cuda")]
struct ExclusiveCudaGraph(CudaGraph);

// SAFETY: `CudaGraphCache` is exclusively owned by a single engine worker thread (never `Sync`);
// moving ownership between threads via `Send` is safe because concurrent access is forbidden by
// Rust's borrow rules.
#[cfg(feature = "cuda")]
unsafe impl Send for ExclusiveCudaGraph {}

pub struct CudaGraphCache {
    enabled: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    failed_once: bool,
    #[cfg(feature = "cuda")]
    graphs: HashMap<usize, ExclusiveCudaGraph>,
}

impl CudaGraphCache {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            failed_once: false,
            #[cfg(feature = "cuda")]
            graphs: HashMap::new(),
        }
    }

    pub fn is_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.enabled && !self.failed_once
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.clear();
        }
    }

    pub fn clear(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.graphs.clear();
        }
    }

    /// Captures `dummy_step` under `key` if CUDA Graphs are enabled and not yet captured.
    /// Callers MUST invoke this with valid dummy device state (and preallocated bucket constants)
    /// *before* loading real request data into the persistent state tensors.
    pub fn ensure_captured<F>(&mut self, device: &Device, key: usize, mut dummy_step: F)
    where
        F: FnMut() -> candle_core::Result<()>,
    {
        #[cfg(feature = "cuda")]
        {
            if !self.enabled || self.failed_once || self.graphs.contains_key(&key) {
                return;
            }
            let Ok(cdev) = device.as_cuda_device() else {
                return;
            };
            let stream = cdev.cuda_stream();
            if !stream.context().has_async_alloc() {
                self.failed_once = true;
                eprintln!(
                    "[vieneu] Cảnh báo: CUDA driver không hỗ trợ cuMemAllocAsync, chạy Device-Resident Batched Eager."
                );
                return;
            }

            let _htod_guard = cdev.enable_cuda_graph_htod_cache();
            for warmup_i in 0..2 {
                if let Err(e) = dummy_step() {
                    self.failed_once = true;
                    eprintln!(
                        "[vieneu] Cảnh báo: warmup CUDA Graph lỗi (key={key}, iter={warmup_i}): {e}, tự động chuyển sang Device-Resident Batched Eager."
                    );
                    let _ = stream.synchronize();
                    return;
                }
            }
            if let Err(e) = stream.synchronize() {
                self.failed_once = true;
                eprintln!(
                    "[vieneu] Cảnh báo: synchronize trước capture CUDA Graph lỗi (key={key}): {e}, tự động chuyển sang Device-Resident Batched Eager."
                );
                return;
            }

            if let Err(e) =
                stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            {
                self.failed_once = true;
                eprintln!(
                    "[vieneu] Cảnh báo: không bắt đầu capture CUDA Graph được (key={key}): {e}, tự động chuyển sang Device-Resident Batched Eager."
                );
                return;
            }

            let step_res = dummy_step();
            let cap_res = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );

            match (step_res, cap_res) {
                (Ok(()), Ok(Some(graph))) => {
                    let _ = graph.upload();
                    self.graphs.insert(key, ExclusiveCudaGraph(graph));
                }
                (step_r, cap_r) => {
                    self.failed_once = true;
                    let detail = match (step_r, cap_r) {
                        (Err(e), _) => format!("step error: {e}"),
                        (_, Err(e)) => format!("end_capture error: {e}"),
                        (_, Ok(None)) => "empty captured graph".to_string(),
                    };
                    eprintln!(
                        "[vieneu] Cảnh báo: không capture được CUDA Graph ({detail}), tự động chuyển sang Device-Resident Batched Eager."
                    );
                    let _ = stream.synchronize();
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, key, &mut dummy_step);
        }
    }

    /// Replays the captured graph for `key`, or runs `eager_step` if disabled / uncaptured /
    /// after a launch failure (latching `failed_once` so subsequent calls go straight to eager).
    pub fn step<F>(&mut self, key: usize, mut eager_step: F) -> candle_core::Result<()>
    where
        F: FnMut() -> candle_core::Result<()>,
    {
        #[cfg(feature = "cuda")]
        if self.enabled && !self.failed_once {
            if let Some(g) = self.graphs.get_mut(&key) {
                match g.0.launch() {
                    Ok(()) => return Ok(()),
                    Err(e) => {
                        self.failed_once = true;
                        eprintln!(
                            "[vieneu] Cảnh báo: lỗi launch CUDA Graph (key={key}): {e}, tự động chuyển sang Device-Resident Batched Eager."
                        );
                    }
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = key;
        eager_step()
    }
}
