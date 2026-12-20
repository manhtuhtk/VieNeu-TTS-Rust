//! Standalone ONNX Runtime dynamic loader, CUDA/cuDNN DLL discovery,
//! pure-Rust Kaldi Mel Filterbank, optional AudioSet music detector,
//! standalone FFmpeg lookup, and Windows JobObject helper.

use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider as _},
    session::Session,
    value::Tensor,
};
use rustfft::{FftPlanner, num_complex::Complex};
use serde_json::Value;
use sha2::{Digest, Sha256};
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
use std::ffi::c_void;
use std::{
    io::{self, Read as _},
    path::{Path, PathBuf},
    process::Child,
    sync::OnceLock,
};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE},
    System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    },
};

const AUDIOSET_SAMPLE_RATE: usize = 16_000;
const AUDIOSET_DEFAULT_SHA256: &str =
    "6739e480a4faf4651f60d2238b0eb8cd58bead2a07ae1da5e2fbc72e3f7c98a6";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KaldiWindow {
    Hanning,
    Povey,
}

// ============================================================================
// 1. Standalone Home Directory Discovery (`VIENEU_HOME` / exe / cwd)
// ============================================================================

fn looks_like_home(dir: &Path) -> bool {
    dir.join("models").is_dir()
        || dir.join("assets").join("voices_v3_turbo.json").is_file()
        || find_ort_lib_in_dir(&dir.join("runtime")).is_some()
}

fn ort_lib_filenames() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "libonnxruntime.dylib",
            "libonnxruntime.1.31.1.dylib",
            "libonnxruntime.1.23.2.dylib",
            "libonnxruntime.1.19.2.dylib",
            "libonnxruntime.1.dylib",
        ]
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        &[
            "libonnxruntime.so",
            "libonnxruntime.so.1.31.1",
            "libonnxruntime.so.1.19.2",
            "libonnxruntime.so.1",
        ]
    }
}

pub(crate) fn is_versioned_unix_ort_lib(file_name: &str, target_os: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if !lower.starts_with("libonnxruntime.") || lower.contains("providers_") {
        return false;
    }
    match target_os {
        "macos" => lower.ends_with(".dylib"),
        "windows" => false,
        _ => lower.contains(".so."),
    }
}

fn find_ort_lib_in_dir(dir: &Path) -> Option<PathBuf> {
    for cand in ort_lib_candidates_in(dir) {
        if cand.is_file() {
            return Some(cand);
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if is_versioned_unix_ort_lib(name, std::env::consts::OS) {
            matches.push((name.to_string(), path));
        }
    }
    matches.sort_by(|a, b| b.0.cmp(&a.0));
    matches.into_iter().next().map(|(_, p)| p)
}

fn ort_cuda_provider_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "onnxruntime_providers_cuda.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime_providers_cuda.dylib"
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        "libonnxruntime_providers_cuda.so"
    }
}

fn ort_lib_candidates_in(dir: &Path) -> Vec<PathBuf> {
    ort_lib_filenames().iter().map(|f| dir.join(f)).collect()
}

/// Resolves the standalone `VieNeu-RS` root directory containing `models/` and `runtime/`.
/// Search order:
/// 1. Explicit `override_home` parameter
/// 2. `VIENEU_HOME` environment variable
/// 3. Ancestors of the current executable (e.g. `target/release/vieneu.exe` -> project root)
/// 4. Ancestors of the current working directory
pub fn resolve_home(override_home: Option<&Path>) -> PathBuf {
    if let Some(p) = override_home {
        if !p.as_os_str().is_empty() {
            return p.to_path_buf();
        }
    }
    if let Ok(env_home) = std::env::var("VIENEU_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            if looks_like_home(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            if looks_like_home(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
        return cwd;
    }
    PathBuf::from(".")
}

// ============================================================================
// 2. Standalone ONNX Runtime & CUDA/cuDNN DLL Discovery
// ============================================================================

/// Resolves standalone ONNX Runtime shared library (API 31 / 1.31.x, or API 23 / 1.23.x on macOS Intel)
/// across Windows (`onnxruntime.dll`), Linux (`libonnxruntime.so`), and macOS (`libonnxruntime.dylib`).
pub fn resolve_onnxruntime_lib(home: &Path) -> Option<PathBuf> {
    if let Ok(cfg) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(cfg.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut search_dirs = vec![home.join("runtime"), home.to_path_buf()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_dirs.push(dir.join("runtime"));
            search_dirs.push(dir.to_path_buf());
        }
    }
    for dir in search_dirs {
        if let Some(found) = find_ort_lib_in_dir(&dir) {
            return Some(found);
        }
    }
    None
}

/// Backward-compatible alias for [`resolve_onnxruntime_lib`].
pub fn resolve_onnxruntime_dll(home: &Path) -> Option<PathBuf> {
    resolve_onnxruntime_lib(home)
}

fn candidate_cuda_dirs(home: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("VIENEU_CUDA_LIB_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if p.is_dir() {
            dirs.push(p);
        }
    }
    let local_cuda = home.join("runtime").join("cuda");
    if local_cuda.is_dir() {
        dirs.push(local_cuda);
    }
    let local_rt = home.join("runtime");
    if local_rt.is_dir() {
        dirs.push(local_rt);
    }
    #[cfg(target_os = "linux")]
    {
        for sys_dir in [
            "/usr/local/cuda/lib64",
            "/usr/local/cuda/targets/x86_64-linux/lib",
            "/usr/local/cuda-13/lib64",
            "/usr/local/cuda-12/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
        ] {
            let p = PathBuf::from(sys_dir);
            if p.is_dir() && !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    dirs
}

fn dir_has_cuda_major(dir: &Path, major: u32) -> bool {
    if dir.join(format!("cudart64_{major}.dll")).is_file()
        || dir.join(format!("libcudart.so.{major}")).is_file()
    {
        return true;
    }
    let prefix = format!("libcudart.so.{major}.");
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.starts_with(&prefix) {
                    return true;
                }
            }
        }
    }
    false
}

/// Detects the installed NVIDIA CUDA Toolkit major version (`12` or `13`) from `VIENEU_CUDA_MAJOR`,
/// local `runtime/cuda`, `CUDA_PATH`, `LD_LIBRARY_PATH` (Unix), or `PATH` (Windows).
pub fn detect_installed_cuda_major(home: &Path) -> Option<u32> {
    if let Ok(env_val) = std::env::var("VIENEU_CUDA_MAJOR") {
        let trimmed = env_val.trim();
        if let Ok(v) = trimmed.parse::<u32>() {
            if matches!(v, 12 | 13) {
                return Some(v);
            }
        }
    }
    let mut dirs = candidate_cuda_dirs(home);
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let base = PathBuf::from(cuda_path.trim());
        let sub = if cfg!(windows) {
            base.join("bin")
        } else {
            base.join("lib64")
        };
        if sub.is_dir() && !dirs.contains(&sub) {
            dirs.push(sub);
        }
    }
    #[cfg(unix)]
    if let Some(ld_var) = std::env::var_os("LD_LIBRARY_PATH") {
        for dir in std::env::split_paths(&ld_var) {
            if dir.is_dir() && !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    #[cfg(windows)]
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.is_dir() && !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    for dir in dirs {
        if dir_has_cuda_major(&dir, 13) {
            return Some(13);
        }
        if dir_has_cuda_major(&dir, 12) {
            return Some(12);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn preload_linux_cuda_libs(home: &Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const std::ffi::c_char, flags: std::ffi::c_int) -> *mut c_void;
    }
    const RTLD_LAZY: std::ffi::c_int = 0x00001;
    const RTLD_GLOBAL: std::ffi::c_int = 0x00100;

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("VIENEU_CUDA_LIB_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if p.is_dir() {
            dirs.push(p);
        }
    }
    for cand in [
        home.join("runtime").join("cuda"),
        home.join("runtime"),
        PathBuf::from("/usr/local/cuda/lib64"),
    ] {
        if cand.is_dir() && !dirs.contains(&cand) {
            dirs.push(cand);
        }
    }

    let prefixes = [
        "libcudart.so.",
        "libcublasLt.so.",
        "libcublas.so.",
        "libcufft.so.",
        "libcurand.so.",
        "libnvrtc.so.",
        "libcudnn.so.",
        "libcudnn_",
    ];

    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.contains(".so")
                && prefixes.iter().any(|pref| name.starts_with(pref))
            {
                files.push((name.to_string(), p));
            }
        }
        if files.is_empty() {
            continue;
        }
        for pref in prefixes {
            let mut matched: Vec<&(String, PathBuf)> = files
                .iter()
                .filter(|(n, _)| n.starts_with(pref))
                .collect();
            matched.sort_by_key(|(n, _)| (n.len(), n.as_str()));
            for (_, path) in matched {
                if let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) {
                    // SAFETY: `c_path` is a valid NUL-terminated path to an existing shared library.
                    unsafe {
                        let _ = dlopen(c_path.as_ptr(), RTLD_LAZY | RTLD_GLOBAL);
                    }
                }
            }
        }
    }
}

pub fn build_cuda_augmented_path(home: &Path) -> Option<std::ffi::OsString> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let rt_dir = home.join("runtime");
    if rt_dir.is_dir() {
        dirs.push(rt_dir);
    }
    for cand in candidate_cuda_dirs(home) {
        let has_cuda = cand.join("cudart64_13.dll").is_file()
            || cand.join("cudart64_12.dll").is_file()
            || cand.join("cudnn64_9.dll").is_file();
        if has_cuda && !dirs.contains(&cand) {
            dirs.push(cand);
        }
    }
    if dirs.is_empty() {
        return None;
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut combined: Vec<PathBuf> = dirs;
    for existing in std::env::split_paths(&current) {
        if !combined.contains(&existing) {
            combined.push(existing);
        }
    }
    std::env::join_paths(combined).ok()
}

fn ensure_cuda_dll_search_path(home: &Path) {
    static CUDA_PATH_INIT: OnceLock<()> = OnceLock::new();
    CUDA_PATH_INIT.get_or_init(|| {
        if let Some(joined) = build_cuda_augmented_path(home) {
            // SAFETY: Executed once inside `OnceLock` prior to dynamic ONNX/CUDA DLL load.
            unsafe {
                std::env::set_var("PATH", joined);
            }
        }
        #[cfg(target_os = "linux")]
        {
            preload_linux_cuda_libs(home);
        }
        #[cfg(windows)]
        {
            if let Some(cuda_dir) = candidate_cuda_dirs(home).into_iter().find(|cand| {
                cand.join("cudart64_13.dll").is_file()
                    || cand.join("cudart64_12.dll").is_file()
                    || cand.join("cudnn64_9.dll").is_file()
            }) {
                let wide: Vec<u16> = cuda_dir
                    .as_os_str()
                    .to_string_lossy()
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                // SAFETY: `wide` is NUL-terminated UTF-16 pointing to an existing directory.
                unsafe {
                    windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW(wide.as_ptr());
                }
            }
        }
    });
}

/// Configures Candle's CPU thread pools. Must be called at process start, before any other
/// thread is spawned and before the first Candle op (its pools are initialised once).
///
/// Candle 0.11 sizes its pools from the *physical* core count and ignores CPU affinity and
/// cgroup CPU quotas, and its barrier pool busy-spins between ops. On VMs/containers that
/// expose more vCPUs than they actually get (Docker `--cpus`, LXC/k8s quotas, oversold
/// hosts with high steal), the spinning workers starve each other and Q8 GGUF synthesis
/// slows down by 5–100×. We therefore size the pools from `available_parallelism()` (which
/// honours affinity and cgroup quotas) and disable the spin phase (workers park right away;
/// measured within noise on dedicated cores).
///
/// `threads > 0` (`--threads N`) forces that count for Candle, rayon and the host decode
/// kernels, overriding `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS` from the environment.
/// With `threads == 0` those variables are respected (and the kernels follow them too);
/// a `CANDLE_BARRIER_POOL_SPIN_LIMIT` the user set always wins.
///
/// Library users who embed `vieneu-tts` should call this once at start-up, before the
/// first Candle op, to get the same behaviour as the CLI.
pub fn configure_candle_threads(threads: usize) {
    let env_threads = |key: &str| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
    };
    // Thread count every pool should agree on: explicit flag, else what the user already
    // configured, else the CPUs this process may actually use (capped at 16 automatically).
    let explicit = if threads > 0 {
        Some(threads)
    } else {
        env_threads("CANDLE_NUM_THREADS").or_else(|| env_threads("RAYON_NUM_THREADS"))
    };
    let n = explicit.unwrap_or_else(crate::fast_f32::auto_candle_threads);
    // The host decode kernels follow an explicit count; otherwise they size themselves
    // from `fast_f32::auto_candle_threads()`.
    crate::fast_f32::set_kernel_threads(explicit.unwrap_or(0));
    let put = |key: &str, val: String, force: bool| {
        if force || std::env::var_os(key).is_none() {
            // SAFETY: documented contract — called at startup while the process is
            // still single-threaded, so no concurrent reader of the environment exists.
            unsafe { std::env::set_var(key, val) };
        }
    };
    let force = threads > 0;
    put("CANDLE_NUM_THREADS", n.to_string(), force);
    put("RAYON_NUM_THREADS", n.to_string(), force);
    put("CANDLE_BARRIER_POOL_SPIN_LIMIT", "0".to_string(), false);
}

/// Default ONNX Runtime intra-op thread count: the physical cores among the CPUs this
/// process may use (affinity / cgroup quota), clamped to 1..=8.
///
/// Python vieneu 3.8.7 uses `cpu_count() // 2`, which equals the physical cores on SMT
/// machines (e.g. i7-1185G7: 8 logical → 4) but halves the threads on VMs without SMT;
/// measured on a 4-vCPU Xeon VM, 2 threads were ~20% slower than 4. Using too many
/// threads, on the other hand, only adds sync cost for the per-token decode GEMVs.
pub fn cpu_threads() -> usize {
    let avail = crate::fast_f32::usable_cpus();
    let physical = allowed_physical_cores().unwrap_or_else(|| num_cpus::get_physical().max(1));
    avail.min(physical).clamp(1, 8)
}

/// Linux: number of distinct physical cores among the CPUs in this process's affinity
/// mask (`Cpus_allowed_list`), so a cpuset like `0,1,16,17` (2 cores × 2 SMT threads)
/// counts 2, not the host's total. `None` where the topology cannot be read.
#[cfg(target_os = "linux")]
fn allowed_physical_cores() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?
        .trim();
    let mut cores = std::collections::HashSet::new();
    for part in list.split(',').filter(|p| !p.is_empty()) {
        let (lo, hi) = match part.split_once('-') {
            Some((a, b)) => (a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?),
            None => {
                let v = part.trim().parse::<usize>().ok()?;
                (v, v)
            }
        };
        for cpu in lo..=hi {
            let topo = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            let read = |f: &str| std::fs::read_to_string(format!("{topo}/{f}")).ok();
            // Offline / absent CPUs have no topology: skip them.
            if let (Some(core), Some(pkg)) = (read("core_id"), read("physical_package_id")) {
                cores.insert((pkg.trim().to_owned(), core.trim().to_owned()));
            }
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(not(target_os = "linux"))]
fn allowed_physical_cores() -> Option<usize> {
    None
}

pub fn get_ort_env(home: &Path) -> Result<&'static Environment, String> {
    static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    let res = ORT_ENV.get_or_init(|| {
        ensure_cuda_dll_search_path(home);
        let primary_lib = ort_lib_filenames()[0];
        let dll = resolve_onnxruntime_lib(home).ok_or_else(|| {
            format!(
                "Không tìm thấy {primary_lib} tại {}/runtime/{primary_lib} (hoặc ORT_DYLIB_PATH).",
                home.display()
            )
        })?;
        let builder = ort::init_from(&dll).map_err(|e| {
            #[cfg(target_os = "linux")]
            if let Some((maj, min)) = detect_linux_glibc_version() {
                if !linux_supports_ort_1_31(Some((maj, min))) {
                    return format!(
                        "Không nạp được {primary_lib} ({}): {e}. Hệ thống đang dùng glibc {maj}.{min} (< 2.28); hãy chạy `vieneu download --ort auto` để tự động tải ONNX Runtime v1.19.2 tương thích.",
                        dll.display()
                    );
                }
            }
            format!("Không nạp được {primary_lib} ({}): {e}", dll.display())
        })?;
        builder
            .with_name("vieneu-rs-onnx")
            .build()
            .map_err(|e| format!("Không khởi tạo được ONNX Runtime Environment: {e}"))
    });
    match res {
        Ok(env) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

pub fn has_cuda_onnx_provider(home: &Path) -> bool {
    ensure_cuda_dll_search_path(home);
    let Some(lib) = resolve_onnxruntime_lib(home) else {
        return false;
    };
    let sibling_cuda = lib
        .parent()
        .map(|p| p.join(ort_cuda_provider_filename()).is_file())
        .unwrap_or(false);
    if !sibling_cuda {
        return false;
    }
    if get_ort_env(home).is_err() {
        return false;
    }
    ep::CUDA::is_available().unwrap_or(false)
}

/// Builds an ONNX Runtime session attaching `CUDAExecutionProvider` (Heuristic cuDNN search)
/// when `want_cuda` is true and available, with transparent fallback to `CPUExecutionProvider`.
pub fn build_ort_session_device(
    home: &Path,
    model_path: &Path,
    want_cuda: bool,
    threads: usize,
) -> Result<(Session, bool), String> {
    let env = get_ort_env(home)?;
    if want_cuda && has_cuda_onnx_provider(home) {
        if let Ok(builder) = Session::builder(env) {
            if let Ok(mut builder) = builder.with_intra_threads(threads) {
                let cuda_ep = ep::CUDA::default()
                    .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic);
                if cuda_ep.register(&mut builder).is_ok() {
                    if let Ok(session) = builder.commit_from_file(model_path) {
                        return Ok((session, true));
                    }
                }
            }
        }
    }
    let session = Session::builder(env)
        .map_err(|e| format!("Không tạo được ONNX SessionBuilder: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("Không cấu hình được số luồng ONNX: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("Không nạp được model ONNX ({}): {e}", model_path.display()))?;
    Ok((session, false))
}

// ============================================================================
// 3. Preclean Manifest Verification & AudioSet Music Detector
// ============================================================================

pub fn preclean_models_dir(home: &Path) -> PathBuf {
    if let Ok(env) = std::env::var("VIENEU_PRECLEAN_MODELS") {
        let trimmed = env.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    home.join("models").join("preclean")
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str, err_msg: &str) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path).map_err(|_| err_msg.to_string())?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(err_msg.to_string());
    }
    let mut file = std::fs::File::open(path).map_err(|_| err_msg.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|_| err_msg.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
        return Err(err_msg.to_string());
    }
    Ok(())
}

pub fn verify_preclean_onnx(home: &Path, rel_key: &str) -> Result<PathBuf, String> {
    let models_dir = preclean_models_dir(home);
    let manifest_path = models_dir.join("onnx-manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|_| "Không tìm thấy models/preclean/onnx-manifest.json.".to_string())?;
    let manifest: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .map_err(|_| "Tệp onnx-manifest.json không hợp lệ.".to_string())?;
    let expected = manifest
        .get(rel_key)
        .and_then(|e| e.get("sha256"))
        .and_then(Value::as_str)
        .filter(|s| s.len() == 64)
        .ok_or_else(|| format!("Thiếu SHA-256 cho `{rel_key}` trong onnx-manifest.json."))?;

    let mut path = models_dir;
    for part in rel_key.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err("Khóa model ONNX không hợp lệ.".to_string());
        }
        path.push(part);
    }
    verify_file_sha256(
        &path,
        expected,
        &format!("Checksum model ONNX `{rel_key}` không khớp."),
    )?;
    Ok(path)
}

#[inline]
fn hz_to_mel(freq_hz: f64) -> f64 {
    1127.0 * (1.0 + freq_hz / 700.0).ln()
}

fn build_kaldi_mel_banks(num_mel_bins: usize) -> Vec<Vec<(usize, f32)>> {
    let num_fft_bins = 256usize;
    let fft_bin_width = AUDIOSET_SAMPLE_RATE as f64 / 512.0;
    let mel_low = hz_to_mel(20.0);
    let mel_high = hz_to_mel(8000.0);
    let mel_delta = (mel_high - mel_low) / (num_mel_bins + 1) as f64;

    let mut banks = Vec::with_capacity(num_mel_bins);
    for b in 0..num_mel_bins {
        let left_mel = mel_low + (b as f64) * mel_delta;
        let center_mel = mel_low + ((b + 1) as f64) * mel_delta;
        let right_mel = mel_low + ((b + 2) as f64) * mel_delta;
        let mut sparse = Vec::new();
        for k in 0..num_fft_bins {
            let m = hz_to_mel(k as f64 * fft_bin_width);
            let up = (m - left_mel) / (center_mel - left_mel);
            let down = (right_mel - m) / (right_mel - center_mel);
            let w = up.min(down);
            if w > 0.0 {
                sparse.push((k, w as f32));
            }
        }
        banks.push(sparse);
    }
    banks
}

fn build_kaldi_window(window_type: KaldiWindow, frame_length: usize) -> Vec<f32> {
    let denom = (frame_length.saturating_sub(1)).max(1) as f64;
    (0..frame_length)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / denom).cos();
            match window_type {
                KaldiWindow::Hanning => hann as f32,
                KaldiWindow::Povey => hann.max(0.0).powf(0.85) as f32,
            }
        })
        .collect()
}

/// Pure-Rust Kaldi Mel Filterbank matching `torchaudio.compliance.kaldi.fbank` (16 kHz).
pub fn kaldi_fbank(
    samples: &[f32],
    num_mel_bins: usize,
    window_type: KaldiWindow,
) -> (usize, Vec<f32>) {
    const FRAME_LEN: usize = 400;
    const FRAME_SHIFT: usize = 160;
    const FFT_SIZE: usize = 512;
    const PREEMPH: f32 = 0.97;

    if samples.len() < FRAME_LEN {
        return (0, Vec::new());
    }
    let num_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
    let window = build_kaldi_window(window_type, FRAME_LEN);
    let banks = build_kaldi_mel_banks(num_mel_bins);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    let mut out = Vec::with_capacity(num_frames * num_mel_bins);
    let mut centered = [0.0f32; FRAME_LEN];
    let mut fft_buf = [Complex::new(0.0f32, 0.0f32); FFT_SIZE];
    let mut power = [0.0f32; 256];

    for frame_idx in 0..num_frames {
        let start = frame_idx * FRAME_SHIFT;
        let slice = &samples[start..start + FRAME_LEN];

        let mean = slice.iter().copied().sum::<f32>() / (FRAME_LEN as f32);
        for i in 0..FRAME_LEN {
            centered[i] = slice[i] - mean;
        }

        fft_buf[0] = Complex::new(centered[0] * (1.0 - PREEMPH) * window[0], 0.0);
        for i in 1..FRAME_LEN {
            let val = (centered[i] - PREEMPH * centered[i - 1]) * window[i];
            fft_buf[i] = Complex::new(val, 0.0);
        }
        for slot in fft_buf.iter_mut().skip(FRAME_LEN) {
            *slot = Complex::new(0.0, 0.0);
        }

        fft.process(&mut fft_buf);
        for k in 0..256 {
            let c = fft_buf[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        for sparse in &banks {
            let mut energy = 0.0f32;
            for &(k, w) in sparse {
                energy += power[k] * w;
            }
            out.push(energy.max(f32::EPSILON).ln());
        }
    }

    (num_frames, out)
}

/// Synchronously estimates background music probability on a short 16 kHz mono clip
/// using local SHA-256-verified AudioSet ONNX classifier (returns `None` if absent).
pub fn detect_music_prob_16k_sync(home: &Path, audio_16k: &[f32]) -> Option<f32> {
    if audio_16k.len() < AUDIOSET_SAMPLE_RATE / 4 {
        return None;
    }
    let classifier_dir = preclean_models_dir(home).join("audioset");
    let model_path = classifier_dir.join("onnx").join("model_int8.onnx");
    let meta_ok = std::fs::symlink_metadata(&model_path)
        .map(|m| m.is_file() && !m.file_type().is_symlink())
        .unwrap_or(false);
    if !meta_ok {
        return None;
    }
    if verify_file_sha256(&model_path, AUDIOSET_DEFAULT_SHA256, "AudioSet SHA mismatch").is_err() {
        return None;
    }
    let preproc_path = classifier_dir.join("preprocessor_config.json");
    let preproc: Value = serde_json::from_str(&std::fs::read_to_string(&preproc_path).ok()?).ok()?;
    let mean = preproc.get("mean").and_then(Value::as_f64).unwrap_or(-4.2677393) as f32;
    let std_val = preproc.get("std").and_then(Value::as_f64).unwrap_or(4.5689974) as f32;
    let num_mel_bins = preproc.get("num_mel_bins").and_then(Value::as_u64).unwrap_or(128) as usize;
    let max_length = preproc.get("max_length").and_then(Value::as_u64).unwrap_or(1024) as usize;

    let env = get_ort_env(home).ok()?;
    let mut session = Session::builder(env)
        .ok()?
        .with_intra_threads(cpu_threads())
        .ok()?
        .commit_from_file(&model_path)
        .ok()?;

    let take = audio_16k.len().min(10 * AUDIOSET_SAMPLE_RATE + 3840);
    let (frames, fbank) = kaldi_fbank(&audio_16k[..take], num_mel_bins, KaldiWindow::Hanning);
    let total_elems = max_length * num_mel_bins;
    let mut input_buf = vec![0.0f32; total_elems];
    let copy_frames = frames.min(max_length);
    if copy_frames > 0 {
        let copy_len = copy_frames * num_mel_bins;
        input_buf[..copy_len].copy_from_slice(&fbank[..copy_len]);
    }
    let denom = std_val * 2.0;
    for v in &mut input_buf {
        *v = (*v - mean) / denom;
    }
    let input_tensor = Tensor::from_array(([1usize, max_length, num_mel_bins], input_buf)).ok()?;
    let outputs = session.run(ort::inputs![input_tensor]).ok()?;
    let (_, logits) = outputs[0].try_extract_tensor::<f32>().ok()?;
    if logits.len() <= 137 {
        return None;
    }
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x.clamp(-50.0, 50.0)).exp());
    let music = sigmoid(logits[137]);
    let accompaniment = [138usize, 139, 140, 217, 218, 219, 258, 259, 260, 261, 262]
        .into_iter()
        .filter(|&i| i < logits.len())
        .map(|i| sigmoid(logits[i]))
        .fold(0.0f32, f32::max);
    Some(music.max(accompaniment))
}

// ============================================================================
// 4. Standalone FFmpeg Lookup & Win32 JobObject
// ============================================================================

fn is_usable_ffmpeg_binary(meta: &std::fs::Metadata) -> bool {
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.len() > 0 && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.len() >= 64 * 1024
    }
}

pub fn resolve_ffmpeg(home: &Path) -> Option<PathBuf> {
    if let Ok(cfg) = std::env::var("VIENEU_FFMPEG_PATH") {
        let p = PathBuf::from(cfg.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let runtime_bin = home
        .join("runtime")
        .join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
    if let Ok(meta) = std::fs::metadata(&runtime_bin) {
        if is_usable_ffmpeg_binary(&meta) {
            return Some(runtime_bin);
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
        if let Ok(meta) = std::fs::metadata(&cand) {
            if is_usable_ffmpeg_binary(&meta) {
                return Some(cand);
            }
        }
    }
    None
}

/// Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Dropping this handle terminates assigned child processes (e.g. `ffmpeg.exe`).
pub struct WinJobObject {
    #[cfg(windows)]
    handle: usize,
}

impl WinJobObject {
    pub fn new() -> io::Result<Self> {
        #[cfg(windows)]
        {
            // SAFETY: Anonymous Job Object owned exclusively by this struct.
            let handle: HANDLE = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(err);
            }
            Ok(Self {
                handle: handle as usize,
            })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {})
        }
    }

    pub fn assign_std_child(&self, child: &Child) -> io::Result<()> {
        #[cfg(windows)]
        {
            let process_handle = child.as_raw_handle();
            if process_handle.is_null() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "null handle"));
            }
            let ok = unsafe {
                AssignProcessToJobObject(self.handle as HANDLE, process_handle as HANDLE)
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(())
        }
    }
}

impl Drop for WinJobObject {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.handle != 0 {
            unsafe {
                CloseHandle(self.handle as HANDLE);
            }
            self.handle = 0;
        }
    }
}

/// Parses a macOS version string such as `"14.4.1"`, `"13.6"`, or `"15"` into `(major, minor)`.
pub fn parse_macos_version_str(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split('.');
    let major: u32 = parts.next()?.trim().parse().ok()?;
    if major < 10 {
        return None;
    }
    let minor: u32 = match parts.next() {
        Some(s) => s.trim().parse().ok()?,
        None => 0,
    };
    Some((major, minor))
}

/// Returns `true` when the macOS version is `14.4` (Sonoma 14.4) or newer, where `CoreML.framework`
/// exports `MLComputePlan` and `MLOptimizationHints` required by ONNX Runtime `>= 1.21` macOS dylibs.
pub fn macos_supports_coreml_14_4(ver: Option<(u32, u32)>) -> bool {
    matches!(ver, Some((maj, min)) if maj > 14 || (maj == 14 && min >= 4))
}

/// Detects the running macOS `(major, minor)` version via `sw_vers -productVersion` (with
/// `SystemVersion.plist` fallback). Respects `VIENEU_MACOS_VERSION` override when set.
pub fn detect_macos_version() -> Option<(u32, u32)> {
    if let Ok(env_ver) = std::env::var("VIENEU_MACOS_VERSION") {
        let trimmed = env_ver.trim();
        if !trimmed.is_empty() {
            return parse_macos_version_str(trimmed);
        }
    }
    #[cfg(target_os = "macos")]
    {
        static MACOS_VER: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        *MACOS_VER.get_or_init(|| {
            if let Ok(out) = std::process::Command::new("sw_vers")
                .arg("-productVersion")
                .output()
            {
                if out.status.success() {
                    if let Ok(s) = std::str::from_utf8(&out.stdout) {
                        if let Some(v) = parse_macos_version_str(s) {
                            return Some(v);
                        }
                    }
                }
            }
            if let Ok(plist) =
                std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            {
                if let Some(pos) = plist.find("ProductVersion") {
                    let rest = &plist[pos..];
                    if let Some(s_start) = rest.find("<string>") {
                        let after = &rest[s_start + "<string>".len()..];
                        if let Some(s_end) = after.find("</string>") {
                            return parse_macos_version_str(&after[..s_end]);
                        }
                    }
                }
            }
            None
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Parses a Linux glibc version string such as `"2.35"`, `"2.39"`, `"2.27"`, or
/// `"ldd (Ubuntu GLIBC 2.35-0ubuntu3.19) 2.35"` into `(major, minor)`.
pub fn parse_glibc_version_str(raw: &str) -> Option<(u32, u32)> {
    let first_line = raw.lines().next()?.trim();
    if first_line.is_empty() {
        return None;
    }
    for token in first_line.split_whitespace().rev() {
        let cleaned = token
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-');
        let core = cleaned.split('-').next().unwrap_or("");
        let mut parts = core.split('.');
        let Some(maj_str) = parts.next() else {
            continue;
        };
        let Some(min_str) = parts.next() else {
            continue;
        };
        if let (Ok(maj), Ok(min)) = (maj_str.parse::<u32>(), min_str.parse::<u32>()) {
            if maj >= 2 {
                return Some((maj, min));
            }
        }
    }
    None
}

/// Returns `true` when the Linux GNU libc version is `2.28` or newer, which is required by
/// official ONNX Runtime `v1.31.1` Linux shared libraries (`manylinux_2_28`).
pub fn linux_supports_ort_1_31(ver: Option<(u32, u32)>) -> bool {
    matches!(ver, Some((maj, min)) if maj > 2 || (maj == 2 && min >= 28))
}

/// Detects the running Linux GNU libc `(major, minor)` version via `gnu_get_libc_version()`
/// (with `ldd --version` fallback). Respects `VIENEU_GLIBC_VERSION` override when set.
pub fn detect_linux_glibc_version() -> Option<(u32, u32)> {
    if let Ok(env_ver) = std::env::var("VIENEU_GLIBC_VERSION") {
        let trimmed = env_ver.trim();
        if !trimmed.is_empty() {
            return parse_glibc_version_str(trimmed);
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static GLIBC_VER: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        *GLIBC_VER.get_or_init(|| {
            unsafe extern "C" {
                fn gnu_get_libc_version() -> *const std::ffi::c_char;
            }
            // SAFETY: `gnu_get_libc_version` returns a static NUL-terminated ASCII string in glibc >= 2.2.5.
            let ptr = unsafe { gnu_get_libc_version() };
            if !ptr.is_null() {
                if let Ok(s) = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str() {
                    if let Some(v) = parse_glibc_version_str(s) {
                        return Some(v);
                    }
                }
            }
            if let Ok(out) = std::process::Command::new("ldd").arg("--version").output() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(v) = parse_glibc_version_str(&text) {
                    return Some(v);
                }
                let err_text = String::from_utf8_lossy(&out.stderr);
                if let Some(v) = parse_glibc_version_str(&err_text) {
                    return Some(v);
                }
            }
            None
        })
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        None
    }
}

/// Hints the OS C/system heap allocator to return freed memory pages back to the OS kernel
/// immediately after dropping ONNX Runtime sessions and model weight buffers.
pub fn trim_process_memory() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
        // SAFETY: `GetProcessHeap` returns the current process heap handle; `HeapCompact` with
        // flags=0 coalesces and decommits unused free blocks safely.
        unsafe {
            let heap = GetProcessHeap();
            if !heap.is_null() {
                let _ = HeapCompact(heap, 0);
            }
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: Standard glibc function releasing free heap pages back to the kernel.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
        }
        // SAFETY: Standard libSystem malloc API; NULL zone relieves all process malloc zones.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

// ============================================================================
// 5. CPU-First Device Preference, System Memory Detection & Runtime Warnings
// ============================================================================

/// Parses a device selection label (`cpu`, `gpu`, `cuda`, `metal`, `0`/`1`, `false`/`true`).
/// Empty string defaults to `false` (CPU-first).
pub fn parse_device_preference_str(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "cpu" | "0" | "false" | "off" => Ok(false),
        "gpu" | "cuda" | "metal" | "1" | "true" | "on" => Ok(true),
        other => Err(format!(
            "Giá trị thiết bị `{other}` không hợp lệ (hỗ trợ: `cpu` [mặc định], `gpu`, `cuda`, `metal`)."
        )),
    }
}

/// Resolves the default GPU opt-in state from `VIENEU_DEVICE` (defaults to `false` = CPU-first).
pub fn resolve_default_want_gpu_from_env() -> bool {
    let Ok(raw) = std::env::var("VIENEU_DEVICE") else {
        return false;
    };
    match parse_device_preference_str(&raw) {
        Ok(want_gpu) => want_gpu,
        Err(msg) => {
            if !warnings_suppressed() {
                eprintln!("[cảnh báo] Biến môi trường VIENEU_DEVICE: {msg} Đang chạy mặc định trên CPU.");
            }
            false
        }
    }
}

fn warnings_suppressed() -> bool {
    matches!(
        std::env::var("VIENEU_SUPPRESS_WARNINGS")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

/// Best-effort detection of `(total_mb, available_mb)` physical RAM (accounting for Linux
/// cgroup memory limits when running inside Docker / Kubernetes containers).
pub fn detect_system_memory_mb() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `dw_length` is initialized to the exact struct size as required by Win32.
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        if ok != 0 && st.ull_total_phys > 0 {
            return Some((
                st.ull_total_phys / (1024 * 1024),
                st.ull_avail_phys / (1024 * 1024),
            ));
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total_kb: Option<u64> = None;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut buffers_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in raw.lines() {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap_or("");
            let val = parts.next().and_then(|s| s.parse::<u64>().ok());
            match (key, val) {
                ("MemTotal:", Some(v)) => total_kb = Some(v),
                ("MemAvailable:", Some(v)) => avail_kb = Some(v),
                ("MemFree:", Some(v)) => free_kb = v,
                ("Buffers:", Some(v)) => buffers_kb = v,
                ("Cached:", Some(v)) => cached_kb = v,
                _ => {}
            }
        }
        let mut total_bytes = total_kb?.saturating_mul(1024);
        let mut avail_bytes = avail_kb
            .unwrap_or_else(|| free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
            .saturating_mul(1024);

        // Honour container cgroup v2 or v1 memory limits when finite (< 1 PiB).
        const MAX_SANE_LIMIT: u64 = 1u64 << 50;
        let cg_limit = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .or_else(|| {
                std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
            })
            .filter(|&lim| lim > 0 && lim < MAX_SANE_LIMIT);
        if let Some(lim) = cg_limit {
            if lim < total_bytes {
                total_bytes = lim;
                let cg_used = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .or_else(|| {
                        std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                            .ok()
                            .and_then(|s| s.trim().parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                avail_bytes = avail_bytes.min(lim.saturating_sub(cg_used));
            }
        }
        Some((total_bytes / (1024 * 1024), avail_bytes / (1024 * 1024)))
    }
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *mut c_void,
                newlen: usize,
            ) -> c_int;
        }
        let mut mem_bytes: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: NUL-terminated ASCII sysctl key writing into a stack-allocated u64.
        let rc = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<c_char>(),
                (&mut mem_bytes as *mut u64).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && mem_bytes > 0 {
            let mb = mem_bytes / (1024 * 1024);
            Some((mb, mb))
        } else {
            None
        }
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Formats actionable runtime warnings when running/downloading the default dense FP32 model
/// (`base` / `enhanced`) on low-RAM or non-AVX2 x86_64 hosts.
pub fn format_base_env_warnings(
    is_dense_fp32: bool,
    is_onnx: bool,
    mem_mb: Option<(u64, u64)>,
    x86_no_avx2: bool,
) -> Vec<String> {
    if !is_dense_fp32 {
        return Vec::new();
    }
    let mut warnings = Vec::new();
    if let Some((total_mb, avail_mb)) = mem_mb {
        let min_avail = if is_onnx { 1350 } else { 800 };
        if total_mb < 1800 || avail_mb < min_avail {
            let est = if is_onnx { "~1.3 GB" } else { "~700–900 MB" };
            warnings.push(format!(
                "[cảnh báo] Bộ nhớ RAM khả dụng thấp (~{avail_mb} MB / tổng {total_mb} MB) cho model FP32 mặc định `base` (cần {est} RAM). Nếu máy chậm hoặc tràn bộ nhớ (OOM), hãy chuyển sang `--model q8` (~450 MB RAM: `vieneu download --model q8`) hoặc `--model nano` (~360 MB RAM: `vieneu download --model nano`)."
            ));
        }
    }
    if !is_onnx && x86_no_avx2 {
        warnings.push(
            "[cảnh báo] CPU x86_64 hiện tại không hỗ trợ tập lệnh AVX2+FMA (thường gặp trên VPS KVM cấu hình `kvm64` / `x86-64-v2`), khiến model `base` FP32 chạy nhân vô hướng chậm hơn ~2–3×. Khuyến nghị: dùng `--model q8` (hỗ trợ SIMD SSSE3 nhanh hơn nhiều: `vieneu download --model q8`) hoặc bật CPU `host-passthrough` trên VPS."
                .to_string(),
        );
    }
    warnings
}

/// Formats an explicit warning when the user opted into GPU (`--gpu` / `--cuda` / `VIENEU_DEVICE=gpu`)
/// and execution fell back to CPU.
pub fn format_gpu_fallback_warning(
    target_os: &str,
    target_arch: &str,
    used_onnx: bool,
    is_nano: bool,
    candle_gpu_compiled: bool,
) -> String {
    if is_nano {
        return "[cảnh báo] Model `nano` (24 kHz siêu nhẹ) được thiết kế chuyên cho CPU nên bỏ qua `--gpu`; đang chạy trên ONNX CPU."
            .to_string();
    }
    if used_onnx {
        return "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) trên backend ONNX nhưng chưa sẵn sàng CUDAExecutionProvider; đang lùi về ONNX CPU. Hãy chạy `vieneu download --ort cuda` và đảm bảo đã cài CUDA 12/13 + cuDNN 9 (kiểm tra bằng `vieneu info`)."
            .to_string();
    }
    match (target_os, target_arch) {
        ("macos", "x86_64") => {
            "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) nhưng bản macOS Intel không bật GPU Metal cho Candle (tránh lỗi shader trên iGPU Intel / AMD cũ); đang chạy tối ưu trên CPU (Accelerate + SIMD)."
                .to_string()
        }
        ("macos", "aarch64") => {
            if candle_gpu_compiled {
                "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) nhưng không khởi tạo được Apple Metal; đang lùi về chạy CPU (Accelerate). Kiểm tra lại bằng `vieneu info`."
                    .to_string()
            } else {
                "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) nhưng bản chạy hiện tại không biên dịch kèm Apple Metal (`--features metal`); đang chạy trên CPU. Tải bản `vieneu-macos-arm64.tar.gz` chính thức hoặc build kèm `--features metal,accelerate`."
                    .to_string()
            }
        }
        _ => {
            if candle_gpu_compiled {
                "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) nhưng không kết nối được NVIDIA CUDA device 0 (kiểm tra driver NVIDIA hoặc cờ `--gpus all` trong Docker); đang lùi về chạy CPU."
                    .to_string()
            } else {
                "[cảnh báo] Đã yêu cầu GPU (`--gpu` / `VIENEU_DEVICE=gpu`) nhưng bản chạy hiện tại không biên dịch kèm Candle CUDA (`Candle compiled: [CPU]`), nên đang chạy trên CPU. Để dùng GPU NVIDIA: (1) Chạy `vieneu download --ort cuda` + `vieneu download --backend onnx` rồi chạy kèm `--gpu` (hoặc `--backend onnx --gpu`), (2) Dùng Docker `ghcr.io/vuisme/vieneu-tts-rust:cuda12` (RTX 30xx/40xx+, sm >= 8.0), hoặc (3) Tự build `cargo build --release --features cuda --bin vieneu`."
                    .to_string()
            }
        }
    }
}

/// Emits dense-FP32 low-RAM / non-AVX2 warnings to `stderr` at most once per process.
pub fn emit_base_env_warnings_once(is_dense_fp32: bool, is_onnx: bool) {
    use std::sync::atomic::{AtomicBool, Ordering};
    if warnings_suppressed() || !is_dense_fp32 {
        return;
    }
    let warnings = format_base_env_warnings(
        is_dense_fp32,
        is_onnx,
        detect_system_memory_mb(),
        !is_onnx && crate::fast_f32::x86_missing_avx2_fma(),
    );
    if warnings.is_empty() {
        return;
    }
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        for w in warnings {
            eprintln!("{w}");
        }
    }
}

/// Emits a GPU-to-CPU fallback warning to `stderr` at most once per process.
pub fn emit_gpu_fallback_warning_once(used_onnx: bool, is_nano: bool) {
    use std::sync::atomic::{AtomicBool, Ordering};
    if warnings_suppressed() {
        return;
    }
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        let msg = format_gpu_fallback_warning(
            std::env::consts::OS,
            std::env::consts::ARCH,
            used_onnx,
            is_nano,
            crate::candle_v3_turbo::candle_has_compiled_gpu(),
        );
        eprintln!("{msg}");
    }
}

#[cfg(test)]
mod env_warning_tests {
    use super::*;

    #[test]
    fn device_preference_defaults_cpu_and_parses_gpu() {
        assert!(!parse_device_preference_str("").unwrap());
        assert!(!parse_device_preference_str("cpu").unwrap());
        assert!(!parse_device_preference_str("CPU").unwrap());
        assert!(!parse_device_preference_str("0").unwrap());
        assert!(!parse_device_preference_str("false").unwrap());
        assert!(parse_device_preference_str("gpu").unwrap());
        assert!(parse_device_preference_str("CUDA").unwrap());
        assert!(parse_device_preference_str("metal").unwrap());
        assert!(parse_device_preference_str("1").unwrap());
        assert!(parse_device_preference_str("true").unwrap());
        assert!(parse_device_preference_str("tpu").is_err());
    }

    #[test]
    fn base_env_warnings_trigger_for_low_ram_and_missing_avx2() {
        assert!(format_base_env_warnings(true, false, Some((16_000, 8_000)), false).is_empty());
        assert!(format_base_env_warnings(false, false, Some((1024, 400)), true).is_empty());

        let low_ram = format_base_env_warnings(true, false, Some((1024, 600)), false);
        assert_eq!(low_ram.len(), 1);
        assert!(low_ram[0].contains("--model q8") && low_ram[0].contains("--model nano"));

        let no_avx = format_base_env_warnings(true, false, Some((8192, 4096)), true);
        assert_eq!(no_avx.len(), 1);
        assert!(no_avx[0].contains("AVX2+FMA") && no_avx[0].contains("SSSE3"));

        let both = format_base_env_warnings(true, false, Some((1024, 512)), true);
        assert_eq!(both.len(), 2);

        // ONNX does not warn about Candle's AVX2 host kernel, but does warn on low RAM (< 1350 MB avail).
        let onnx_low = format_base_env_warnings(true, true, Some((4096, 1100)), true);
        assert_eq!(onnx_low.len(), 1);
        assert!(onnx_low[0].contains("RAM"));
    }

    #[test]
    fn gpu_fallback_warnings_are_platform_specific() {
        let win_cpu_bin = format_gpu_fallback_warning("windows", "x86_64", false, false, false);
        assert!(win_cpu_bin.contains("Candle compiled: [CPU]") && win_cpu_bin.contains("--ort cuda"));

        let lin_cuda_bin = format_gpu_fallback_warning("linux", "x86_64", false, false, true);
        assert!(lin_cuda_bin.contains("NVIDIA CUDA device 0") && lin_cuda_bin.contains("--gpus all"));

        let mac_intel = format_gpu_fallback_warning("macos", "x86_64", false, false, false);
        assert!(mac_intel.contains("macOS Intel") && mac_intel.contains("Accelerate"));

        let mac_arm = format_gpu_fallback_warning("macos", "aarch64", false, false, true);
        assert!(mac_arm.contains("Apple Metal"));

        let onnx = format_gpu_fallback_warning("linux", "x86_64", true, false, false);
        assert!(onnx.contains("CUDAExecutionProvider"));

        let nano = format_gpu_fallback_warning("linux", "x86_64", false, true, true);
        assert!(nano.contains("nano") && nano.contains("CPU"));
    }
}
