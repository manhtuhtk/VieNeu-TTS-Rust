//! OpenAI-compatible HTTP API Server (`vieneu serve`) built on Axum 0.8 + Tokio.
//!
//! Design highlights:
//! - Dedicated worker OS thread owns `VieNeuEngine` exclusively so GPU/CPU inference
//!   never holds a `MutexGuard` across `.await` and serializes VRAM cleanly.
//! - True chunk-by-chunk HTTP streaming (`Transfer-Encoding: chunked`) via `MOSS decode_step`
//!   delivering ~150-200 ms time-to-first-audio for `response_format = "pcm"` or `"stream": true`.
//! - Full OpenAI TTS SDK drop-in compatibility (`/v1/audio/speech`, `/v1/models`, voice aliases)
//!   plus native VieNeu zero-shot Voice Cloning (`/v1/voices/clone`, `/v1/audio/clone`, `DELETE /v1/voices/{id}`)
//!   and G2P inspection (`/v1/g2p`).

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use futures_util::stream;
use rand::{SeedableRng, rngs::StdRng};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    collections::VecDeque,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, mpsc::error::TrySendError, oneshot};
use vieneu_tts::{
    BackendPreference, BatchQuantumHandle, BatchUtteranceReq, ModelVariant, NANO_MODEL_REPO,
    PresetVoiceInfo, STREAM_CODEC_HOP_FRAMES, StreamChunkSink, StreamSendStatus, SynthParams,
    VOICE_MODEL, VOICE_MODEL_ENHANCED, VieNeuEngine, VoiceProfile, WinJobObject,
    max_expected_frames, phonemize_text_with_emotions, resolve_ffmpeg, syllable_count,
    trim_process_memory, vietnamese_to_slug, write_wav_pcm16_mono,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_BODY_BYTES: usize = 25 * 1024 * 1024; // 25 MB for audio uploads
const STREAM_CHANNEL_CAPACITY: usize = 512;

use vieneu_tts::synth_opts::{OPENAI_VOICE_ALIASES, SynthOverrides, map_openai_voice_alias as map_openai_alias};

pub struct ServerConfig {
    pub home: PathBuf,
    pub host: String,
    pub port: u16,
    pub variant: ModelVariant,
    pub backend: BackendPreference,
    pub want_cuda: bool,
    pub threads: usize,
    pub api_key: Option<String>,
    pub idle_timeout_secs: u64,
    pub max_batch_size: Option<usize>,
    pub max_streams: Option<usize>,
    pub use_cuda_graphs: bool,
    /// Synthesis knobs from the command line; each request's own fields override them.
    pub defaults: SynthOverrides,
}

struct ServerMeta {
    model_name: String,
    backend_label: String,
    sample_rate: u32,
    default_voice: String,
    preset_infos: Vec<PresetVoiceInfo>,
    idle_timeout_secs: u64,
    max_batch_size: usize,
    max_streams: usize,
    cuda_graphs: bool,
    model_loaded: Arc<AtomicBool>,
    /// Server-wide synthesis defaults (from `vieneu serve` flags).
    defaults: SynthOverrides,
    /// v3-Nano honours `speed`; v3-Turbo has no speaking-rate control.
    is_nano: bool,
}

struct EngineReloadConfig {
    home: PathBuf,
    variant: ModelVariant,
    backend: BackendPreference,
    threads: usize,
    want_cuda: bool,
    idle_timeout_secs: u64,
    max_batch_size: Option<usize>,
    max_streams: Option<usize>,
    use_cuda_graphs: bool,
}

fn apply_batch_config(
    engine: &mut VieNeuEngine,
    max_batch_size: Option<usize>,
    max_streams: Option<usize>,
    use_cuda_graphs: bool,
) {
    let max_batch = max_batch_size.unwrap_or_else(|| engine.max_batch_size());
    let max_streams = max_streams.unwrap_or_else(|| engine.max_streams());
    let graphs = use_cuda_graphs && engine.use_cuda_graphs();
    engine.set_batch_config(max_batch, max_streams, graphs);
}

#[derive(Clone)]
struct ApiState {
    home: PathBuf,
    api_key: Option<String>,
    meta: Arc<ServerMeta>,
    tx: mpsc::Sender<EngineCmd>,
}

struct SpeechOutput {
    wav_samples: Vec<f32>,
    sample_rate: u32,
    synth_ms: u64,
    seconds: f64,
    rtf: f64,
    secs_score: Option<f32>,
}

struct G2pChunkInfo {
    normalized: String,
    phonemes: String,
    syllables: usize,
    frame_cap: usize,
    token_ids: Vec<i64>,
    context: String,
    emotion: String,
    /// Speaker-embedding steering dose of this chunk (0 = not steered).
    steer_dose: f32,
    style_weights: [f32; 3],
    varispeed: f32,
    acoustic: String,
    gap_secs: f64,
}

fn elapsed_ms_u64(epoch: Instant) -> u64 {
    epoch.elapsed().as_millis().min(u64::MAX as u128) as u64
}

struct StreamSinkStats {
    buffered_bytes: AtomicUsize,
    last_drain_ms: AtomicU64,
    epoch: Instant,
}

struct ChannelStreamSink {
    tx: mpsc::Sender<Result<Bytes, String>>,
    stats: Arc<StreamSinkStats>,
}

impl ChannelStreamSink {
    fn err_sender(&self) -> mpsc::Sender<Result<Bytes, String>> {
        self.tx.clone()
    }
}

fn new_stream_channel() -> (
    ChannelStreamSink,
    mpsc::Receiver<Result<Bytes, String>>,
    Arc<StreamSinkStats>,
) {
    let (tx, rx) = mpsc::channel::<Result<Bytes, String>>(STREAM_CHANNEL_CAPACITY);
    let stats = Arc::new(StreamSinkStats {
        buffered_bytes: AtomicUsize::new(0),
        last_drain_ms: AtomicU64::new(0),
        epoch: Instant::now(),
    });
    let sink = ChannelStreamSink {
        tx,
        stats: stats.clone(),
    };
    (sink, rx, stats)
}

fn saturating_sub_atomic(atom: &AtomicUsize, n: usize) {
    let mut cur = atom.load(Ordering::Acquire);
    while let Err(actual) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(n),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        cur = actual;
    }
}

fn mark_stream_item_drained(item: &Result<Bytes, String>, stats: &StreamSinkStats) {
    stats
        .last_drain_ms
        .store(elapsed_ms_u64(stats.epoch), Ordering::Release);
    if let Ok(bytes) = item {
        saturating_sub_atomic(&stats.buffered_bytes, bytes.len());
    }
}

impl StreamChunkSink for ChannelStreamSink {
    fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    fn buffered_bytes(&self) -> usize {
        self.stats.buffered_bytes.load(Ordering::Acquire)
    }

    fn last_drain_age_ms(&self) -> u64 {
        elapsed_ms_u64(self.stats.epoch)
            .saturating_sub(self.stats.last_drain_ms.load(Ordering::Acquire))
    }

    fn try_send_bytes(&mut self, data: Vec<u8>) -> StreamSendStatus {
        if data.is_empty() {
            return if self.tx.is_closed() {
                StreamSendStatus::Closed
            } else {
                StreamSendStatus::Sent
            };
        }
        let len = data.len();
        // Increment before try_send so the async consumer can never decrement below zero.
        let prev = self.stats.buffered_bytes.fetch_add(len, Ordering::AcqRel);
        if prev == 0 {
            self.stats
                .last_drain_ms
                .store(elapsed_ms_u64(self.stats.epoch), Ordering::Release);
        }
        match self.tx.try_send(Ok(Bytes::from(data))) {
            Ok(()) => StreamSendStatus::Sent,
            Err(TrySendError::Full(_)) => {
                saturating_sub_atomic(&self.stats.buffered_bytes, len);
                StreamSendStatus::Full
            }
            Err(TrySendError::Closed(_)) => {
                saturating_sub_atomic(&self.stats.buffered_bytes, len);
                StreamSendStatus::Closed
            }
        }
    }

    fn send_error(&mut self, err: String) {
        let _ = self.tx.try_send(Err(err));
    }
}

fn sink_send_blocking(sink: &mut dyn StreamChunkSink, data: Vec<u8>) -> Result<(), String> {
    let wait_started = Instant::now();
    loop {
        if sink.is_closed() {
            return Err("Client disconnected".to_string());
        }
        match sink.try_send_bytes(data.clone()) {
            StreamSendStatus::Sent => return Ok(()),
            StreamSendStatus::Closed => return Err("Client disconnected".to_string()),
            StreamSendStatus::Full => {
                if wait_started.elapsed() > Duration::from_secs(60) {
                    return Err("Client read timeout".to_string());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

struct PendingBatchMeta {
    started: Instant,
    sr: u32,
    rerank_emb: Option<Vec<f32>>,
    reply: oneshot::Sender<Result<SpeechOutput, String>>,
}

struct PendingBatchItem {
    req: BatchUtteranceReq,
    meta: PendingBatchMeta,
}

enum EngineCmd {
    SynthesizeBatch {
        text: String,
        voice: String,
        custom_profile: Option<VoiceProfile>,
        params: SynthParams,
        seed: Option<u64>,
        reply: oneshot::Sender<Result<SpeechOutput, String>>,
    },
    SynthesizeStream {
        text: String,
        voice: String,
        custom_profile: Option<VoiceProfile>,
        params: SynthParams,
        seed: Option<u64>,
        wav_header: bool,
        sink: ChannelStreamSink,
    },
    EnrollClone {
        ref_path: PathBuf,
        name: String,
        denoise: bool,
        use_ref_codes: bool,
        reply: oneshot::Sender<Result<VoiceProfile, String>>,
    },
    OneShotClone {
        ref_path: PathBuf,
        text: String,
        params: SynthParams,
        seed: Option<u64>,
        reply: oneshot::Sender<Result<SpeechOutput, String>>,
    },
    OneShotCloneStream {
        ref_path: PathBuf,
        text: String,
        params: SynthParams,
        seed: Option<u64>,
        wav_header: bool,
        sink: ChannelStreamSink,
    },
    G2p {
        text: String,
        params: SynthParams,
        reply: oneshot::Sender<Result<Vec<G2pChunkInfo>, String>>,
    },
    Unload {
        reply: oneshot::Sender<bool>,
    },
}

#[cfg(test)]
fn run_idle_loop<E, C>(
    mut slot: Option<E>,
    mut rx: mpsc::Receiver<C>,
    idle_timeout: Option<Duration>,
    loaded_flag: Arc<AtomicBool>,
    mut on_idle_unload: impl FnMut(),
    mut dispatch: impl FnMut(&mut Option<E>, &AtomicBool, C),
) {
    loaded_flag.store(slot.is_some(), Ordering::Release);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("failed to build VieNeu engine worker timer runtime");

    loop {
        let next_cmd = match (&slot, idle_timeout) {
            (Some(_), Some(dur)) => {
                match rt.block_on(async { tokio::time::timeout(dur, rx.recv()).await }) {
                    Ok(Some(cmd)) => Some(cmd),
                    Ok(None) => break,
                    Err(_) => {
                        slot = None;
                        loaded_flag.store(false, Ordering::Release);
                        trim_process_memory();
                        on_idle_unload();
                        None
                    }
                }
            }
            _ => match rt.block_on(rx.recv()) {
                Some(cmd) => Some(cmd),
                None => break,
            },
        };
        if let Some(cmd) = next_cmd {
            dispatch(&mut slot, &loaded_flag, cmd);
            loaded_flag.store(slot.is_some(), Ordering::Release);
        }
    }
}

fn ensure_engine_loaded<'a>(
    slot: &'a mut Option<VieNeuEngine>,
    cfg: &EngineReloadConfig,
    loaded_flag: &AtomicBool,
) -> Result<&'a mut VieNeuEngine, String> {
    if slot.is_none() {
        let t0 = Instant::now();
        let mut eng = VieNeuEngine::load_variant_with_backend(
            &cfg.home,
            &cfg.variant,
            cfg.backend,
            cfg.threads,
            cfg.want_cuda,
        )?;
        apply_batch_config(
            &mut eng,
            cfg.max_batch_size,
            cfg.max_streams,
            cfg.use_cuda_graphs,
        );
        eprintln!(
            "[vieneu] Đã nạp lại model {} ({}) trong {} ms.",
            eng.model_name(),
            eng.backend_label,
            t0.elapsed().as_millis()
        );
        loaded_flag.store(true, Ordering::Release);
        *slot = Some(eng);
    }
    Ok(slot.as_mut().unwrap())
}

fn deliver_ready_batch_utterances(
    engine: &mut VieNeuEngine,
    handle: &mut BatchQuantumHandle,
    metas: &mut [Option<PendingBatchMeta>],
) {
    for (idx, res) in engine.take_ready_utterances(handle) {
        let Some(meta) = metas.get_mut(idx).and_then(Option::take) else {
            continue;
        };
        let out = res.map(|mut wav| {
            let synth_ms = meta.started.elapsed().as_millis() as u64;
            normalize_peak(&mut wav);
            let secs_score = meta
                .rerank_emb
                .as_deref()
                .and_then(|emb| engine.measure_similarity_to_emb(&wav, meta.sr, emb).ok());
            let seconds = wav.len() as f64 / meta.sr as f64;
            let rtf = if seconds > 0.0 {
                (synth_ms as f64 / 1000.0) / seconds
            } else {
                0.0
            };
            SpeechOutput {
                wav_samples: wav,
                sample_rate: meta.sr,
                synth_ms,
                seconds,
                rtf,
                secs_score,
            }
        });
        let _ = meta.reply.send(out);
    }
}

fn fail_pending_batch_metas(metas: &mut [Option<PendingBatchMeta>], err: &str) {
    for slot in metas.iter_mut() {
        if let Some(meta) = slot.take() {
            let _ = meta.reply.send(Err(err.to_string()));
        }
    }
}

fn handle_worker_cmd(
    slot: &mut Option<VieNeuEngine>,
    reload_cfg: &EngineReloadConfig,
    loaded_flag: &AtomicBool,
    pending_batches: &mut VecDeque<PendingBatchItem>,
    active_batch: &mut Option<(BatchQuantumHandle, Vec<Option<PendingBatchMeta>>)>,
    cmd: EngineCmd,
) -> bool {
    match cmd {
        EngineCmd::Unload { reply } => {
            if let Some(engine) = slot.as_mut() {
                engine.cancel_all_streams("Model unloaded");
            }
            while let Some(item) = pending_batches.pop_front() {
                let _ = item.meta.reply.send(Err("Model unloaded".to_string()));
            }
            if let Some((_, mut metas)) = active_batch.take() {
                fail_pending_batch_metas(&mut metas, "Model unloaded");
            }
            let was_loaded = slot.take().is_some();
            if was_loaded {
                loaded_flag.store(false, Ordering::Release);
                trim_process_memory();
                eprintln!("[vieneu] Đã giải phóng model khỏi RAM/VRAM theo yêu cầu API.");
            }
            let _ = reply.send(was_loaded);
            true
        }
        EngineCmd::SynthesizeBatch {
            text,
            voice,
            custom_profile,
            params,
            seed,
            reply,
        } => {
            match ensure_engine_loaded(slot, reload_cfg, loaded_flag) {
                Ok(engine) => {
                    if engine.is_batched_turbo_enabled() {
                        match resolve_emb_and_codes(engine, &voice, custom_profile.as_ref()) {
                            Ok(resolved) => {
                                pending_batches.push_back(PendingBatchItem {
                                    req: BatchUtteranceReq {
                                        text,
                                        speaker_emb: resolved.speaker_emb,
                                        ref_codes: resolved.ref_codes,
                                        raw_ref_emb: resolved.raw_ref_emb,
                                        params,
                                        is_cloning: resolved.is_cloning,
                                        seed,
                                    },
                                    meta: PendingBatchMeta {
                                        started: Instant::now(),
                                        sr: engine.sample_rate(),
                                        rerank_emb: None,
                                        reply,
                                    },
                                });
                            }
                            Err(e) => {
                                let _ = reply.send(Err(e));
                            }
                        }
                    } else {
                        let res = handle_batch(
                            engine,
                            &text,
                            &voice,
                            custom_profile.as_ref(),
                            &params,
                            seed,
                        );
                        let _ = reply.send(res);
                    }
                }
                Err(e) => {
                    let _ = reply.send(Err(e));
                }
            }
            false
        }
        EngineCmd::SynthesizeStream {
            text,
            voice,
            custom_profile,
            params,
            seed,
            wav_header,
            mut sink,
        } => {
            let err_tx = sink.err_sender();
            match ensure_engine_loaded(slot, reload_cfg, loaded_flag) {
                Ok(engine) => {
                    if engine.is_batched_turbo_enabled() {
                        match resolve_emb_and_codes(engine, &voice, custom_profile.as_ref()) {
                            Ok(resolved) => {
                                let res = engine
                                    .plan_stream_request(
                                        &text,
                                        &resolved.speaker_emb,
                                        resolved.ref_codes.as_deref(),
                                        &params,
                                        seed,
                                        wav_header,
                                        Box::new(sink),
                                    )
                                    .and_then(|req| engine.enqueue_stream_request(req));
                                if let Err(e) = res {
                                    let _ = err_tx.try_send(Err(e));
                                }
                            }
                            Err(e) => {
                                let _ = err_tx.try_send(Err(e));
                            }
                        }
                    } else {
                        handle_stream(
                            engine,
                            &text,
                            &voice,
                            custom_profile.as_ref(),
                            &params,
                            seed,
                            wav_header,
                            &mut sink,
                        );
                    }
                }
                Err(e) => {
                    let _ = err_tx.try_send(Err(e));
                }
            }
            false
        }
        EngineCmd::EnrollClone {
            ref_path,
            name,
            denoise,
            use_ref_codes,
            reply,
        } => {
            let res = ensure_engine_loaded(slot, reload_cfg, loaded_flag).and_then(|engine| {
                engine.enroll_voice_profile(&ref_path, &name, denoise, use_ref_codes)
            });
            let _ = std::fs::remove_file(&ref_path);
            let _ = reply.send(res);
            false
        }
        EngineCmd::OneShotClone {
            ref_path,
            text,
            params,
            seed,
            reply,
        } => {
            match ensure_engine_loaded(slot, reload_cfg, loaded_flag) {
                Ok(engine) => {
                    if engine.is_batched_turbo_enabled() {
                        let profile_res = engine.enroll_voice_profile(
                            &ref_path,
                            "http-oneshot",
                            params.denoise,
                            params.use_ref_codes,
                        );
                        let _ = std::fs::remove_file(&ref_path);
                        match profile_res {
                            Ok(profile) => {
                                let rerank_emb = Some(profile.rerank_emb().to_vec());
                                pending_batches.push_back(PendingBatchItem {
                                    req: BatchUtteranceReq {
                                        text,
                                        speaker_emb: profile.speaker_emb,
                                        ref_codes: profile.codes,
                                        raw_ref_emb: profile.raw_ref_emb,
                                        params,
                                        is_cloning: true,
                                        seed,
                                    },
                                    meta: PendingBatchMeta {
                                        started: Instant::now(),
                                        sr: engine.sample_rate(),
                                        rerank_emb,
                                        reply,
                                    },
                                });
                            }
                            Err(e) => {
                                let _ = reply.send(Err(e));
                            }
                        }
                    } else {
                        let res = handle_oneshot_clone(engine, &ref_path, &text, &params, seed);
                        let _ = std::fs::remove_file(&ref_path);
                        let _ = reply.send(res);
                    }
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&ref_path);
                    let _ = reply.send(Err(e));
                }
            }
            false
        }
        EngineCmd::OneShotCloneStream {
            ref_path,
            text,
            params,
            seed,
            wav_header,
            mut sink,
        } => {
            let err_tx = sink.err_sender();
            match ensure_engine_loaded(slot, reload_cfg, loaded_flag) {
                Ok(engine) => {
                    if engine.is_batched_turbo_enabled() {
                        let profile_res = engine.enroll_voice_profile(
                            &ref_path,
                            "http-oneshot-stream",
                            params.denoise,
                            params.use_ref_codes,
                        );
                        let _ = std::fs::remove_file(&ref_path);
                        match profile_res {
                            Ok(profile) => {
                                let res = engine
                                    .plan_stream_request(
                                        &text,
                                        &profile.speaker_emb,
                                        profile.codes.as_deref(),
                                        &params,
                                        seed,
                                        wav_header,
                                        Box::new(sink),
                                    )
                                    .and_then(|req| engine.enqueue_stream_request(req));
                                if let Err(e) = res {
                                    let _ = err_tx.try_send(Err(e));
                                }
                            }
                            Err(e) => {
                                let _ = err_tx.try_send(Err(e));
                            }
                        }
                    } else {
                        handle_oneshot_clone_stream(
                            engine,
                            &ref_path,
                            &text,
                            &params,
                            seed,
                            wav_header,
                            &mut sink,
                        );
                        let _ = std::fs::remove_file(&ref_path);
                    }
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&ref_path);
                    let _ = err_tx.try_send(Err(e));
                }
            }
            false
        }
        EngineCmd::G2p {
            text,
            params,
            reply,
        } => {
            let res = ensure_engine_loaded(slot, reload_cfg, loaded_flag).map(|engine| {
                let steer_strength = engine.steer_strength(&params);
                let steer_emotions = steer_strength.is_some();
                let planned = vieneu_tts::plan_prosody_chunks(
                    engine.g2p(),
                    &text,
                    params.max_chars,
                    [1.0, 0.0, 0.0],
                    params.prosody_mode,
                    params.style_override,
                    params.emotion_override,
                    steer_strength,
                );
                planned
                    .into_iter()
                    .map(|chunk| {
                        let phonemes = phonemize_text_with_emotions(engine.g2p(), &chunk.text);
                        let syllables = syllable_count(&phonemes);
                        let frame_cap = max_expected_frames(&phonemes);
                        let token_ids = engine.encode_phonemes(&phonemes);
                        G2pChunkInfo {
                            normalized: chunk.text,
                            phonemes,
                            syllables,
                            frame_cap,
                            token_ids,
                            context: chunk.context_label.to_string(),
                            emotion: chunk.emotion.as_str().to_string(),
                            steer_dose: if steer_emotions {
                                vieneu_tts::emotion_steer::effective_dose(
                                    chunk.emotion,
                                    params.emotion_strength,
                                )
                            } else {
                                0.0
                            },
                            style_weights: chunk.style_weights,
                            varispeed: chunk.varispeed,
                            acoustic: chunk.acoustic.as_str().to_string(),
                            gap_secs: chunk.post_gap_secs,
                        }
                    })
                    .collect()
            });
            let _ = reply.send(res);
            false
        }
    }
}

fn spawn_engine_worker(
    initial_engine: VieNeuEngine,
    reload_cfg: EngineReloadConfig,
    model_loaded: Arc<AtomicBool>,
) -> mpsc::Sender<EngineCmd> {
    let (tx, mut rx) = mpsc::channel::<EngineCmd>(128);
    let idle_timeout = (reload_cfg.idle_timeout_secs > 0)
        .then(|| Duration::from_secs(reload_cfg.idle_timeout_secs));
    std::thread::Builder::new()
        .name("vieneu-engine-worker".to_string())
        .spawn(move || {
            let idle_secs = reload_cfg.idle_timeout_secs;
            let mut slot: Option<VieNeuEngine> = Some(initial_engine);
            let mut pending_batches: VecDeque<PendingBatchItem> = VecDeque::new();
            let mut active_batch: Option<(BatchQuantumHandle, Vec<Option<PendingBatchMeta>>)> =
                None;
            let mut fallback_rng = StdRng::from_entropy();
            model_loaded.store(slot.is_some(), Ordering::Release);
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("failed to build VieNeu engine worker timer runtime");

            loop {
                let has_work = !pending_batches.is_empty()
                    || active_batch.is_some()
                    || slot.as_ref().is_some_and(|e| e.has_stream_work());

                if !has_work {
                    let next_cmd = match (&slot, idle_timeout) {
                        (Some(_), Some(dur)) => {
                            match rt.block_on(async { tokio::time::timeout(dur, rx.recv()).await })
                            {
                                Ok(Some(cmd)) => Some(cmd),
                                Ok(None) => break,
                                Err(_) => {
                                    slot = None;
                                    model_loaded.store(false, Ordering::Release);
                                    trim_process_memory();
                                    eprintln!(
                                        "[vieneu] Đã tự động giải phóng model khỏi RAM/VRAM sau {idle_secs}s nhàn rỗi."
                                    );
                                    None
                                }
                            }
                        }
                        _ => match rt.block_on(rx.recv()) {
                            Some(cmd) => Some(cmd),
                            None => break,
                        },
                    };
                    if let Some(cmd) = next_cmd {
                        let unloaded = handle_worker_cmd(
                            &mut slot,
                            &reload_cfg,
                            &model_loaded,
                            &mut pending_batches,
                            &mut active_batch,
                            cmd,
                        );
                        model_loaded.store(slot.is_some(), Ordering::Release);
                        if unloaded {
                            continue;
                        }
                        while let Ok(extra) = rx.try_recv() {
                            let unloaded_extra = handle_worker_cmd(
                                &mut slot,
                                &reload_cfg,
                                &model_loaded,
                                &mut pending_batches,
                                &mut active_batch,
                                extra,
                            );
                            model_loaded.store(slot.is_some(), Ordering::Release);
                            if unloaded_extra {
                                break;
                            }
                        }
                    }
                    continue;
                }

                // Drain immediately ready commands so concurrent HTTP requests coalesce cleanly.
                let mut unloaded = false;
                while let Ok(cmd) = rx.try_recv() {
                    if handle_worker_cmd(
                        &mut slot,
                        &reload_cfg,
                        &model_loaded,
                        &mut pending_batches,
                        &mut active_batch,
                        cmd,
                    ) {
                        model_loaded.store(slot.is_some(), Ordering::Release);
                        unloaded = true;
                        break;
                    }
                }
                model_loaded.store(slot.is_some(), Ordering::Release);
                if unloaded {
                    continue;
                }

                if let Some(engine) = slot.as_mut() {
                    while active_batch.is_none() && !pending_batches.is_empty() {
                        if !engine.is_batched_turbo_enabled() || engine.max_batch_size() <= 1 {
                            while let Some(item) = pending_batches.pop_front() {
                                let _ = item.meta.reply.send(Err(
                                    "Batched Turbo mode không còn khả dụng.".to_string(),
                                ));
                            }
                            break;
                        }
                        let take_n = engine.max_batch_size().max(1).min(pending_batches.len());
                        let mut reqs = Vec::with_capacity(take_n);
                        let mut metas = Vec::with_capacity(take_n);
                        for _ in 0..take_n {
                            if let Some(item) = pending_batches.pop_front() {
                                reqs.push(item.req);
                                metas.push(Some(item.meta));
                            }
                        }
                        match engine.start_batch_utterances(reqs, &mut fallback_rng) {
                            Ok(mut handle) => {
                                deliver_ready_batch_utterances(engine, &mut handle, &mut metas);
                                if handle.is_done() {
                                    fail_pending_batch_metas(
                                        &mut metas,
                                        "Batch kết thúc mà không trả về audio.",
                                    );
                                } else {
                                    active_batch = Some((handle, metas));
                                }
                            }
                            Err(e) => {
                                fail_pending_batch_metas(&mut metas, &e);
                            }
                        }
                    }

                    let has_streams = engine.has_stream_work();
                    let mut any_stream_progress = false;
                    if has_streams {
                        for _ in 0..STREAM_CODEC_HOP_FRAMES {
                            if !engine.has_stream_work() {
                                break;
                            }
                            match engine.tick_streams() {
                                Ok(progressed) => {
                                    any_stream_progress |= progressed;
                                }
                                Err(e) => {
                                    eprintln!("[vieneu] Lỗi stream scheduler: {e}");
                                    engine.cancel_all_streams(&e);
                                    break;
                                }
                            }
                        }
                    }

                    if let Some((mut handle, mut metas)) = active_batch.take() {
                        let batch_frames = if has_streams { 12 } else { 64 };
                        match engine.step_batch_utterances(&mut handle, batch_frames) {
                            Ok(done) => {
                                deliver_ready_batch_utterances(engine, &mut handle, &mut metas);
                                if done || handle.is_done() {
                                    fail_pending_batch_metas(
                                        &mut metas,
                                        "Batch kết thúc mà không trả về audio.",
                                    );
                                } else {
                                    active_batch = Some((handle, metas));
                                }
                            }
                            Err(e) => {
                                deliver_ready_batch_utterances(engine, &mut handle, &mut metas);
                                fail_pending_batch_metas(&mut metas, &e);
                            }
                        }
                    } else if has_streams && !any_stream_progress && engine.has_stream_work() {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                } else {
                    while let Some(item) = pending_batches.pop_front() {
                        let _ = item
                            .meta
                            .reply
                            .send(Err("Engine chưa được nạp.".to_string()));
                    }
                    if let Some((_, mut metas)) = active_batch.take() {
                        fail_pending_batch_metas(&mut metas, "Engine chưa được nạp.");
                    }
                }
                model_loaded.store(slot.is_some(), Ordering::Release);
            }
        })
        .expect("failed to spawn VieNeu engine worker thread");
    tx
}

struct ResolvedServerVoice {
    speaker_emb: Vec<f32>,
    ref_codes: Option<Vec<Vec<i64>>>,
    nano_style: Option<Vec<Vec<f32>>>,
    raw_ref_emb: Option<Vec<f32>>,
    is_cloning: bool,
}

fn resolve_emb_and_codes(
    engine: &VieNeuEngine,
    voice: &str,
    custom_profile: Option<&VoiceProfile>,
) -> Result<ResolvedServerVoice, String> {
    if let Some(p) = custom_profile {
        return Ok(ResolvedServerVoice {
            speaker_emb: p.speaker_emb.clone(),
            ref_codes: p.codes.clone(),
            nano_style: p.nano_style.clone(),
            raw_ref_emb: p.raw_ref_emb.clone(),
            is_cloning: true,
        });
    }
    let mapped = map_openai_alias(voice.trim());
    let query = if mapped.is_empty() {
        None
    } else {
        Some(mapped)
    };
    let preset = engine.resolve_preset_voice(query).ok_or_else(|| {
        format!("Không tìm thấy giọng `{voice}`. Gọi GET /v1/voices để xem danh sách.")
    })?;
    Ok(ResolvedServerVoice {
        speaker_emb: preset.speaker_emb.clone(),
        ref_codes: preset.codes.clone(),
        nano_style: preset.nano_style.clone(),
        raw_ref_emb: None,
        is_cloning: false,
    })
}

fn normalize_peak(samples: &mut [f32]) {
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 0.891 {
        let scale = 0.891 / peak;
        for x in samples {
            *x *= scale;
        }
    }
}

fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    }
}

fn handle_batch(
    engine: &mut VieNeuEngine,
    text: &str,
    voice: &str,
    custom_profile: Option<&VoiceProfile>,
    params: &SynthParams,
    seed: Option<u64>,
) -> Result<SpeechOutput, String> {
    let resolved = resolve_emb_and_codes(engine, voice, custom_profile)?;
    let sr = engine.sample_rate();
    let mut rng = make_rng(seed);
    let started = Instant::now();
    let mut wav = engine.infer_text_with_voice_and_ref(
        text,
        &resolved.speaker_emb,
        resolved.ref_codes.as_deref(),
        resolved.nano_style.as_deref(),
        resolved.raw_ref_emb.as_deref(),
        params,
        resolved.is_cloning,
        &mut rng,
    )?;
    let synth_ms = started.elapsed().as_millis() as u64;
    normalize_peak(&mut wav);
    let seconds = wav.len() as f64 / sr as f64;
    let rtf = if seconds > 0.0 {
        (synth_ms as f64 / 1000.0) / seconds
    } else {
        0.0
    };
    Ok(SpeechOutput {
        wav_samples: wav,
        sample_rate: sr,
        synth_ms,
        seconds,
        rtf,
        secs_score: None,
    })
}

fn streaming_wav_header(sample_rate: u32) -> [u8; 44] {
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&(sample_rate * 2).to_le_bytes());
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes());
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    hdr
}

fn encode_wav_pcm16_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn samples_to_pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-0.98, 0.98) * 32767.0).clamp(-32768.0, 32767.0) as i16;
        pcm.extend_from_slice(&q.to_le_bytes());
    }
    pcm
}

fn handle_stream(
    engine: &mut VieNeuEngine,
    text: &str,
    voice: &str,
    custom_profile: Option<&VoiceProfile>,
    params: &SynthParams,
    seed: Option<u64>,
    wav_header: bool,
    sink: &mut dyn StreamChunkSink,
) {
    let resolved = match resolve_emb_and_codes(engine, voice, custom_profile) {
        Ok(v) => v,
        Err(e) => {
            sink.send_error(e);
            return;
        }
    };
    let sr = engine.sample_rate();
    if wav_header {
        let hdr = streaming_wav_header(sr);
        if sink_send_blocking(sink, hdr.to_vec()).is_err() {
            return;
        }
    }
    let mut rng = make_rng(seed);
    let res = engine.infer_stream_text_with_voice(
        text,
        &resolved.speaker_emb,
        resolved.ref_codes.as_deref(),
        resolved.nano_style.as_deref(),
        params,
        &mut rng,
        |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            let pcm = samples_to_pcm16_bytes(chunk);
            sink_send_blocking(sink, pcm)
        },
    );
    if let Err(e) = res {
        sink.send_error(e);
    }
}

fn handle_oneshot_clone(
    engine: &mut VieNeuEngine,
    ref_path: &Path,
    text: &str,
    params: &SynthParams,
    seed: Option<u64>,
) -> Result<SpeechOutput, String> {
    let profile = engine.enroll_voice_profile(
        ref_path,
        "http-oneshot",
        params.denoise,
        params.use_ref_codes,
    )?;
    let sr = engine.sample_rate();
    let mut rng = make_rng(seed);
    let started = Instant::now();
    let mut wav = engine.infer_text_with_voice_and_ref(
        text,
        &profile.speaker_emb,
        profile.codes.as_deref(),
        profile.nano_style.as_deref(),
        profile.raw_ref_emb.as_deref(),
        params,
        true,
        &mut rng,
    )?;
    let synth_ms = started.elapsed().as_millis() as u64;
    normalize_peak(&mut wav);
    let secs_score = engine
        .measure_similarity_to_emb(&wav, sr, profile.rerank_emb())
        .ok();
    let seconds = wav.len() as f64 / sr as f64;
    let rtf = if seconds > 0.0 {
        (synth_ms as f64 / 1000.0) / seconds
    } else {
        0.0
    };
    Ok(SpeechOutput {
        wav_samples: wav,
        sample_rate: sr,
        synth_ms,
        seconds,
        rtf,
        secs_score,
    })
}

fn handle_oneshot_clone_stream(
    engine: &mut VieNeuEngine,
    ref_path: &Path,
    text: &str,
    params: &SynthParams,
    seed: Option<u64>,
    wav_header: bool,
    sink: &mut dyn StreamChunkSink,
) {
    let profile = match engine.enroll_voice_profile(
        ref_path,
        "http-oneshot-stream",
        params.denoise,
        params.use_ref_codes,
    ) {
        Ok(v) => v,
        Err(e) => {
            sink.send_error(e);
            return;
        }
    };
    let sr = engine.sample_rate();
    if wav_header {
        let hdr = streaming_wav_header(sr);
        if sink_send_blocking(sink, hdr.to_vec()).is_err() {
            return;
        }
    }
    let mut rng = make_rng(seed);
    let res = engine.infer_stream_text_with_voice(
        text,
        &profile.speaker_emb,
        profile.codes.as_deref(),
        profile.nano_style.as_deref(),
        params,
        &mut rng,
        |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            let pcm = samples_to_pcm16_bytes(chunk);
            sink_send_blocking(sink, pcm)
        },
    );
    if let Err(e) = res {
        sink.send_error(e);
    }
}

// ============================================================================
// Custom Voice Profile Storage (`<home>/voices/<slug>.json`)
// ============================================================================

pub use vieneu_tts::synth_opts::{sanitize_voice_id, voices_dir};

fn slugify_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == ' ' || ch == '-' || ch == '_') && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
        if out.len() >= 48 {
            break;
        }
    }
    let cleaned = out.trim_matches('-').to_string();
    if cleaned.is_empty() {
        format!("voice-{}", &uuid::Uuid::new_v4().to_string()[..8])
    } else {
        cleaned
    }
}

pub fn list_custom_voices(home: &Path) -> Vec<Value> {
    let dir = voices_dir(home);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(id) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Ok(profile) = VoiceProfile::load_from_file(&p) {
            items.push(json!({
                "id": id,
                "name": profile.name,
                "model": profile.model,
                "created_at": profile.created_at,
                "embedding_dim": profile.speaker_emb.len(),
                "code_frames": profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
            }));
        }
    }
    items.sort_by(|a, b| {
        a.get("id")
            .and_then(Value::as_str)
            .cmp(&b.get("id").and_then(Value::as_str))
    });
    items
}

pub fn load_custom_voice_if_exists(home: &Path, voice: &str) -> Option<VoiceProfile> {
    vieneu_tts::load_saved_voice(home, voice)
}

// ============================================================================
// Optional FFmpeg Transcoding (`mp3` / `opus` / `flac` / `aac`)
// ============================================================================

fn transcode_wav_if_needed(
    home: &Path,
    samples: &[f32],
    sample_rate: u32,
    format: &str,
) -> Result<(Vec<u8>, String), String> {
    match format {
        "wav" => Ok((
            encode_wav_pcm16_bytes(samples, sample_rate),
            "audio/wav".to_string(),
        )),
        "pcm" => Ok((
            samples_to_pcm16_bytes(samples),
            format!("audio/pcm; rate={sample_rate}; encoding=signed-int; bits=16; channels=1"),
        )),
        "mp3" | "opus" | "flac" | "aac" => {
            let ffmpeg = resolve_ffmpeg(home).ok_or_else(|| {
                if cfg!(windows) {
                    format!(
                        "Định dạng `{format}` cần `ffmpeg` (không tìm thấy `runtime/ffmpeg.exe` hoặc `ffmpeg` trên PATH). Hãy dùng `wav` hoặc `pcm`."
                    )
                } else {
                    format!(
                        "Định dạng `{format}` cần `ffmpeg` (không tìm thấy `ffmpeg` trên PATH; cài bằng `sudo apt install ffmpeg` hoặc `brew install ffmpeg`). Hãy dùng `wav` hoặc `pcm`."
                    )
                }
            })?;
            let id = uuid::Uuid::new_v4();
            let in_wav = std::env::temp_dir().join(format!("vieneu-http-in-{id}.wav"));
            let (ext, codec_args, mime): (&str, &[&str], &'static str) = match format {
                "mp3" => ("mp3", &["-c:a", "libmp3lame", "-b:a", "192k"], "audio/mpeg"),
                "opus" => ("ogg", &["-c:a", "libopus", "-b:a", "96k"], "audio/ogg"),
                "flac" => ("flac", &["-c:a", "flac"], "audio/flac"),
                "aac" => ("m4a", &["-c:a", "aac", "-b:a", "160k"], "audio/mp4"),
                _ => unreachable!(),
            };
            let out_file = std::env::temp_dir().join(format!("vieneu-http-out-{id}.{ext}"));
            write_wav_pcm16_mono(&in_wav, samples, sample_rate)?;

            let job = WinJobObject::new().map_err(|e| format!("JobObject lỗi: {e}"))?;
            let mut cmd = std::process::Command::new(&ffmpeg);
            cmd.arg("-y")
                .arg("-i")
                .arg(&in_wav)
                .args(codec_args)
                .arg(&out_file)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Không chạy được FFmpeg: {e}"))?;
            let _ = job.assign_std_child(&child);
            let status = child
                .wait()
                .map_err(|e| format!("Lỗi chờ FFmpeg: {e}"))?;
            let _ = std::fs::remove_file(&in_wav);
            if !status.success() {
                let _ = std::fs::remove_file(&out_file);
                return Err(format!("FFmpeg không chuyển đổi được sang `{format}`."));
            }
            let bytes = std::fs::read(&out_file)
                .map_err(|e| format!("Không đọc được tệp `{format}` sau khi mã hoá: {e}"))?;
            let _ = std::fs::remove_file(&out_file);
            Ok((bytes, mime.to_string()))
        }
        other => Err(format!(
            "Định dạng `response_format` không hỗ trợ: `{other}` (hỗ trợ: wav, pcm, mp3, opus, flac, aac)."
        )),
    }
}

// ============================================================================
// HTTP Middleware (CORS + Optional Bearer Auth) & Error Helper
// ============================================================================

fn err_json(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
}

async fn cors_and_auth_middleware(
    State(state): State<ApiState>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return with_cors_headers(StatusCode::NO_CONTENT.into_response());
    }
    let path = req.uri().path();
    if path != "/health" {
        if let Some(ref expected) = state.api_key {
            let provided = req
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .map(str::trim);
            if provided != Some(expected.as_str()) {
                return with_cors_headers(err_json(
                    StatusCode::UNAUTHORIZED,
                    "Thiếu hoặc sai API key (`Authorization: Bearer <key>`).",
                ));
            }
        }
    }
    let resp = next.run(req).await;
    with_cors_headers(resp)
}

fn with_cors_headers(mut resp: Response) -> Response {
    let h = resp.headers_mut();
    h.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type"),
    );
    h.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("X-Synthesis-Ms, X-Audio-Seconds, X-RTF, X-Backend, X-SECS"),
    );
    resp
}

// ============================================================================
// Route Handlers
// ============================================================================

async fn handle_health(State(state): State<ApiState>) -> impl IntoResponse {
    let custom_count = list_custom_voices(&state.home).len();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "model": state.meta.model_name,
        "backend": state.meta.backend_label,
        "model_loaded": state.meta.model_loaded.load(Ordering::Acquire),
        "idle_timeout_secs": state.meta.idle_timeout_secs,
        "max_batch_size": state.meta.max_batch_size,
        "max_streams": state.meta.max_streams,
        "cuda_graphs": state.meta.cuda_graphs,
        "sample_rate": state.meta.sample_rate,
        "preset_voices": state.meta.preset_infos.len(),
        "custom_voices": custom_count,
    }))
}

async fn handle_models_unload(State(state): State<ApiState>) -> Response {
    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::Unload { reply: reply_tx })
        .await
        .is_err()
    {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
    }
    match reply_rx.await {
        Ok(unloaded) => Json(json!({
            "status": "ok",
            "unloaded": unloaded,
            "model_loaded": state.meta.model_loaded.load(Ordering::Acquire),
        }))
        .into_response(),
        Err(_) => err_json(StatusCode::INTERNAL_SERVER_ERROR, "Worker bị gián đoạn."),
    }
}

async fn handle_models(State(state): State<ApiState>) -> impl IntoResponse {
    let active = state.meta.model_name.as_str();
    let data = vec![
        json!({
            "id": VOICE_MODEL,
            "object": "model",
            "owned_by": "pnnbao-ump",
            "default": true,
            "gated": false,
            "active": VOICE_MODEL == active,
        }),
        json!({
            "id": NANO_MODEL_REPO,
            "object": "model",
            "owned_by": "pnnbao-ump",
            "default": false,
            "gated": false,
            "active": NANO_MODEL_REPO == active,
        }),
        json!({
            "id": VOICE_MODEL_ENHANCED,
            "object": "model",
            "owned_by": "blaze-voice-ai",
            "default": false,
            "gated": true,
            "gated_url": format!("https://huggingface.co/{VOICE_MODEL_ENHANCED}"),
            "active": VOICE_MODEL_ENHANCED == active,
        }),
        json!({
            "id": "tts-1",
            "object": "model",
            "owned_by": "openai-compat-alias",
            "active": false,
        }),
        json!({
            "id": "tts-1-hd",
            "object": "model",
            "owned_by": "openai-compat-alias",
            "active": false,
        }),
    ];
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

async fn handle_voices(State(state): State<ApiState>) -> impl IntoResponse {
    let aliases: serde_json::Map<String, Value> = OPENAI_VOICE_ALIASES
        .iter()
        .map(|(k, v)| ((*k).to_string(), Value::String((*v).to_string())))
        .collect();
    Json(json!({
        "default_voice": state.meta.default_voice,
        "preset_count": state.meta.preset_infos.len(),
        "presets": state.meta.preset_infos,
        "openai_aliases": aliases,
        "custom": list_custom_voices(&state.home),
    }))
}

async fn handle_voice_get(
    State(state): State<ApiState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let query = raw_id.trim();
    if let Some(profile) = load_custom_voice_if_exists(&state.home, query) {
        return Json(json!({
            "kind": "custom",
            "id": query,
            "name": profile.name,
            "model": profile.model,
            "created_at": profile.created_at,
            "embedding_dim": profile.speaker_emb.len(),
            "code_frames": profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
        }))
        .into_response();
    }
    let mapped = map_openai_alias(query);
    let q_slug = vietnamese_to_slug(mapped);
    if let Some(info) = state.meta.preset_infos.iter().find(|p| {
        p.id == q_slug
            || p.name.eq_ignore_ascii_case(mapped)
            || p.aliases
                .iter()
                .any(|a| a.eq_ignore_ascii_case(mapped) || vietnamese_to_slug(a) == q_slug)
    }) {
        return Json(json!({
            "kind": "preset",
            "voice": info,
        }))
        .into_response();
    }
    err_json(StatusCode::NOT_FOUND, format!("Không tìm thấy giọng `{query}`."))
}

#[derive(Deserialize)]
struct SpeechRequest {
    #[allow(dead_code)]
    model: Option<String>,
    input: String,
    voice: Option<String>,
    response_format: Option<String>,
    stream: Option<bool>,
    #[serde(flatten)]
    opts: SynthOverrides,
}

/// Request knobs on top of the server defaults: `(params, seed)`.
fn resolve_params(meta: &ServerMeta, req: &SynthOverrides) -> (SynthParams, Option<u64>) {
    let mut merged = meta.defaults.clone();
    merged.merge(req);
    let mut params = merged.apply(&SynthParams::default());
    if req.emotion_ref.is_some() && params.emotion_ref.is_some() {
        params.emotion_ref_allow_paths = false;
    }
    (params, merged.seed)
}

/// Headers telling a client that part of its request had no effect.
fn notice_headers(meta: &ServerMeta, req: &SynthOverrides, stream_buffered: bool) -> Vec<(HeaderName, HeaderValue)> {
    let mut out = Vec::new();
    if (req.steps.is_some() || req.cfg.is_some() || req.sway.is_some()) && !meta.is_nano {
        out.push((
            HeaderName::from_static("x-vieneu-warning"),
            HeaderValue::from_static("steps/cfg/sway are only supported by the nano model; ignored"),
        ));
    }
    if (req.emotion_strength.is_some() || req.emotion_ref_weight.is_some()) && meta.is_nano {
        out.push((
            HeaderName::from_static("x-vieneu-warning"),
            HeaderValue::from_static(
                "emotion_strength/emotion_ref_weight only apply to v3-Turbo; ignored (nano keeps post-processing emotions)",
            ),
        ));
    }
    if req.clone_candidates.is_some() && meta.is_nano {
        out.push((
            HeaderName::from_static("x-vieneu-warning"),
            HeaderValue::from_static("clone_candidates only applies to v3-Turbo; ignored"),
        ));
    }
    if stream_buffered {
        out.push((
            HeaderName::from_static("x-vieneu-stream"),
            HeaderValue::from_static("buffered; only wav and pcm stream"),
        ));
    }
    out
}

fn build_streaming_response(
    chunk_rx: mpsc::Receiver<Result<Bytes, String>>,
    stats: Arc<StreamSinkStats>,
    wav_header: bool,
    sample_rate: u32,
    backend_label: Option<&str>,
    notices: Vec<(HeaderName, HeaderValue)>,
) -> Response {
    let byte_stream = stream::unfold((chunk_rx, stats), |(mut rx, stats)| async move {
        let item = rx.recv().await?;
        mark_stream_item_drained(&item, &stats);
        let mapped = item.map_err(std::io::Error::other);
        Some((mapped, (rx, stats)))
    });
    let content_type = if wav_header {
        "audio/wav".to_string()
    } else {
        format!(
            "audio/pcm; rate={sample_rate}; encoding=signed-int; bits=16; channels=1"
        )
    };
    let mut resp = Response::new(Body::from_stream(byte_stream));
    if let Ok(ct) = HeaderValue::from_str(&content_type) {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    if let Some(label) = backend_label {
        if let Ok(val) = HeaderValue::from_str(label) {
            resp.headers_mut()
                .insert(HeaderName::from_static("x-backend"), val);
        }
    }
    resp.headers_mut().extend(notices);
    resp
}

async fn handle_audio_speech(
    State(state): State<ApiState>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let text = req.input.trim().to_string();
    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Trường `input` không được để trống.");
    }
    let voice = req
        .voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(state.meta.default_voice.as_str())
        .to_string();
    let format = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    let custom_profile = load_custom_voice_if_exists(&state.home, &voice);
    let (params, seed) = resolve_params(&state.meta, &req.opts);
    let want_stream = req.stream.unwrap_or(false) || format == "pcm";
    let notices = notice_headers(
        &state.meta,
        &req.opts,
        want_stream && format != "wav" && format != "pcm",
    );

    if want_stream && (format == "wav" || format == "pcm") {
        let wav_header = format == "wav";
        let (sink, chunk_rx, stats) = new_stream_channel();
        let cmd = EngineCmd::SynthesizeStream {
            text,
            voice,
            custom_profile,
            params,
            seed,
            wav_header,
            sink,
        };
        if state.tx.send(cmd).await.is_err() {
            return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
        }
        return build_streaming_response(
            chunk_rx,
            stats,
            wav_header,
            state.meta.sample_rate,
            Some(state.meta.backend_label.as_str()),
            notices,
        );
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::SynthesizeBatch {
            text,
            voice,
            custom_profile,
            params,
            seed,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
    }
    let out = match reply_rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return err_json(StatusCode::BAD_REQUEST, e),
        Err(_) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, "Worker bị gián đoạn."),
    };
    let home = state.home.clone();
    let format_clone = format.clone();
    let encoded = tokio::task::spawn_blocking(move || {
        transcode_wav_if_needed(&home, &out.wav_samples, out.sample_rate, &format_clone)
            .map(|(b, m)| (b, m, out.synth_ms, out.seconds, out.rtf))
    })
    .await;
    match encoded {
        Ok(Ok((bytes, mime, synth_ms, seconds, rtf))) => {
            let mut resp = (StatusCode::OK, bytes).into_response();
            let h = resp.headers_mut();
            if let Ok(ct) = HeaderValue::from_str(&mime) {
                h.insert(header::CONTENT_TYPE, ct);
            }
            let _ = HeaderValue::from_str(&synth_ms.to_string())
                .map(|v| h.insert(HeaderName::from_static("x-synthesis-ms"), v));
            let _ = HeaderValue::from_str(&format!("{seconds:.3}"))
                .map(|v| h.insert(HeaderName::from_static("x-audio-seconds"), v));
            let _ = HeaderValue::from_str(&format!("{rtf:.3}"))
                .map(|v| h.insert(HeaderName::from_static("x-rtf"), v));
            let _ = HeaderValue::from_str(&state.meta.backend_label)
                .map(|v| h.insert(HeaderName::from_static("x-backend"), v));
            h.extend(notices);
            resp
        }
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Lỗi mã hoá audio: {e}"),
        ),
    }
}

#[derive(Deserialize)]
struct CloneEnrollJson {
    name: String,
    id: Option<String>,
    audio_base64: String,
    #[serde(flatten)]
    opts: SynthOverrides,
}

async fn write_temp_audio(bytes: &[u8], ext_hint: &str) -> Result<PathBuf, String> {
    if bytes.is_empty() {
        return Err("Tệp âm thanh mẫu bị rỗng.".to_string());
    }
    let clean_ext: String = ext_hint
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    let ext = if clean_ext.is_empty() {
        "wav".to_string()
    } else {
        clean_ext
    };
    let path = std::env::temp_dir().join(format!("vieneu-upload-{}.{ext}", uuid::Uuid::new_v4()));
    std::fs::write(&path, bytes).map_err(|e| format!("Không lưu được tệp mẫu tạm: {e}"))?;
    Ok(path)
}

async fn handle_voices_clone(
    State(state): State<ApiState>,
    headers: HeaderMap,
    req: Request,
) -> Response {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (name, id_opt, audio_bytes, ext_hint, opts) =
        if ct.starts_with("multipart/form-data") {
            let mut mp = match <Multipart as axum::extract::FromRequest<ApiState>>::from_request(
                req, &state,
            )
            .await
            {
                Ok(m) => m,
                Err(e) => {
                    return err_json(StatusCode::BAD_REQUEST, format!("Multipart lỗi: {e}"));
                }
            };
            let mut name = String::new();
            let mut id_opt = None;
            let mut audio_bytes = Vec::new();
            let mut ext_hint = "wav".to_string();
            let mut opts = SynthOverrides::default();
            while let Ok(Some(field)) = mp.next_field().await {
                let fname = field.name().unwrap_or("").to_string();
                match fname.as_str() {
                    "name" => {
                        if let Ok(t) = field.text().await {
                            name = t.trim().to_string();
                        }
                    }
                    "id" => {
                        if let Ok(t) = field.text().await {
                            let s = t.trim().to_string();
                            if !s.is_empty() {
                                id_opt = Some(s);
                            }
                        }
                    }
                    "audio" | "file" | "ref" => {
                        if let Some(orig) = field.file_name() {
                            if let Some(ext) = Path::new(orig).extension().and_then(|s| s.to_str()) {
                                ext_hint = ext.to_string();
                            }
                        }
                        match field.bytes().await {
                            Ok(b) => audio_bytes = b.to_vec(),
                            Err(e) => {
                                return err_json(
                                    StatusCode::BAD_REQUEST,
                                    format!("Lỗi đọc tệp mẫu: {e}"),
                                );
                            }
                        }
                    }
                    other => {
                        let other = other.to_string();
                        if let Ok(t) = field.text().await
                            && let Err(e) = opts.set_from_str(&other, &t)
                        {
                            return err_json(StatusCode::BAD_REQUEST, e);
                        }
                    }
                }
            }
            (name, id_opt, audio_bytes, ext_hint, opts)
        } else {
            let body_bytes = match axum::body::to_bytes(req.into_body(), MAX_BODY_BYTES).await {
                Ok(b) => b,
                Err(e) => {
                    return err_json(StatusCode::BAD_REQUEST, format!("Đọc body lỗi: {e}"));
                }
            };
            let parsed: CloneEnrollJson = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("JSON không hợp lệ: {e}")),
            };
            let decoded = match base64::engine::general_purpose::STANDARD
                .decode(parsed.audio_base64.trim())
            {
                Ok(b) => b,
                Err(e) => {
                    return err_json(
                        StatusCode::BAD_REQUEST,
                        format!("`audio_base64` không hợp lệ: {e}"),
                    );
                }
            };
            (
                parsed.name.trim().to_string(),
                parsed.id,
                decoded,
                "wav".to_string(),
                parsed.opts,
            )
        };
    let (enroll_params, _) = resolve_params(&state.meta, &opts);
    let (denoise, use_ref_codes) = (enroll_params.denoise, enroll_params.use_ref_codes);

    if name.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Thiếu trường `name` cho giọng clone.");
    }
    let voice_id = match id_opt {
        Some(raw) => match sanitize_voice_id(&raw) {
            Ok(id) => id,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
        },
        None => slugify_name(&name),
    };
    let ref_path = match write_temp_audio(&audio_bytes, &ext_hint).await {
        Ok(p) => p,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };

    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::EnrollClone {
            ref_path,
            name: name.clone(),
            denoise,
            use_ref_codes,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
    }

    let profile = match reply_rx.await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return err_json(StatusCode::BAD_REQUEST, e),
        Err(_) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, "Worker bị gián đoạn."),
    };
    let save_path = voices_dir(&state.home).join(format!("{voice_id}.json"));
    if let Err(e) = profile.save_to_file(&save_path) {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
    }

    (
        StatusCode::CREATED,
        Json(json!({
            "id": voice_id,
            "name": profile.name,
            "model": profile.model,
            "created_at": profile.created_at,
            "embedding_dim": profile.speaker_emb.len(),
            "code_frames": profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
        })),
    )
        .into_response()
}

async fn handle_voices_delete(
    State(state): State<ApiState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let id = match sanitize_voice_id(&raw_id) {
        Ok(v) => v,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let path = voices_dir(&state.home).join(format!("{id}.json"));
    if !path.is_file() {
        return err_json(StatusCode::NOT_FOUND, format!("Không tìm thấy giọng `{id}`."));
    }
    if let Err(e) = std::fs::remove_file(&path) {
        return err_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Không xoá được giọng `{id}`: {e}"),
        );
    }
    Json(json!({ "deleted": true, "id": id })).into_response()
}

#[derive(Deserialize)]
struct OneShotCloneJson {
    input: String,
    audio_base64: String,
    response_format: Option<String>,
    stream: Option<bool>,
    #[serde(flatten)]
    opts: SynthOverrides,
}

async fn handle_audio_clone(
    State(state): State<ApiState>,
    headers: HeaderMap,
    req: Request,
) -> Response {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (text, audio_bytes, ext_hint, format, want_stream, opts) =
        if ct.starts_with("multipart/form-data") {
            let mut mp = match <Multipart as axum::extract::FromRequest<ApiState>>::from_request(
                req, &state,
            )
            .await
            {
                Ok(m) => m,
                Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("Multipart lỗi: {e}")),
            };
            let mut text = String::new();
            let mut audio_bytes = Vec::new();
            let mut ext_hint = "wav".to_string();
            let mut format = "wav".to_string();
            let mut stream_flag = false;
            let mut opts = SynthOverrides::default();
            while let Ok(Some(field)) = mp.next_field().await {
                let fname = field.name().unwrap_or("").to_string();
                match fname.as_str() {
                    "input" | "text" => {
                        if let Ok(t) = field.text().await {
                            text = t.trim().to_string();
                        }
                    }
                    "response_format" => {
                        if let Ok(t) = field.text().await {
                            format = t.trim().to_ascii_lowercase();
                        }
                    }
                    "stream" => {
                        if let Ok(t) = field.text().await {
                            stream_flag =
                                matches!(t.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes");
                        }
                    }
                    "audio" | "file" | "ref" => {
                        if let Some(orig) = field.file_name() {
                            if let Some(ext) = Path::new(orig).extension().and_then(|s| s.to_str()) {
                                ext_hint = ext.to_string();
                            }
                        }
                        if let Ok(b) = field.bytes().await {
                            audio_bytes = b.to_vec();
                        }
                    }
                    other => {
                        let other = other.to_string();
                        if let Ok(t) = field.text().await
                            && let Err(e) = opts.set_from_str(&other, &t)
                        {
                            return err_json(StatusCode::BAD_REQUEST, e);
                        }
                    }
                }
            }
            (text, audio_bytes, ext_hint, format, stream_flag, opts)
        } else {
            let body_bytes = match axum::body::to_bytes(req.into_body(), MAX_BODY_BYTES).await {
                Ok(b) => b,
                Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("Đọc body lỗi: {e}")),
            };
            let parsed: OneShotCloneJson = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("JSON không hợp lệ: {e}")),
            };
            let decoded = match base64::engine::general_purpose::STANDARD
                .decode(parsed.audio_base64.trim())
            {
                Ok(b) => b,
                Err(e) => {
                    return err_json(
                        StatusCode::BAD_REQUEST,
                        format!("`audio_base64` không hợp lệ: {e}"),
                    );
                }
            };
            (
                parsed.input.trim().to_string(),
                decoded,
                "wav".to_string(),
                parsed
                    .response_format
                    .unwrap_or_else(|| "wav".to_string())
                    .to_ascii_lowercase(),
                parsed.stream.unwrap_or(false),
                parsed.opts,
            )
        };
    let (params, seed) = resolve_params(&state.meta, &opts);

    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Thiếu trường `input` (văn bản cần đọc).");
    }
    let ref_path = match write_temp_audio(&audio_bytes, &ext_hint).await {
        Ok(p) => p,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };

    let notices = notice_headers(
        &state.meta,
        &opts,
        want_stream && format != "wav" && format != "pcm",
    );
    if (want_stream || format == "pcm") && (format == "wav" || format == "pcm") {
        let wav_header = format == "wav";
        let (sink, chunk_rx, stats) = new_stream_channel();
        let cmd = EngineCmd::OneShotCloneStream {
            ref_path,
            text,
            params,
            seed,
            wav_header,
            sink,
        };
        if let Err(send_err) = state.tx.send(cmd).await {
            if let EngineCmd::OneShotCloneStream { ref_path, .. } = send_err.0 {
                let _ = std::fs::remove_file(ref_path);
            }
            return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
        }
        return build_streaming_response(
            chunk_rx,
            stats,
            wav_header,
            state.meta.sample_rate,
            None,
            notices,
        );
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::OneShotClone {
            ref_path,
            text,
            params,
            seed,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
    }
    let out = match reply_rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return err_json(StatusCode::BAD_REQUEST, e),
        Err(_) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, "Worker bị gián đoạn."),
    };
    let home = state.home.clone();
    let encoded = tokio::task::spawn_blocking(move || {
        transcode_wav_if_needed(&home, &out.wav_samples, out.sample_rate, &format).map(|(b, m)| {
            (b, m, out.synth_ms, out.seconds, out.rtf, out.secs_score)
        })
    })
    .await;
    match encoded {
        Ok(Ok((bytes, mime, synth_ms, seconds, rtf, secs_score))) => {
            let mut resp = (StatusCode::OK, bytes).into_response();
            let h = resp.headers_mut();
            if let Ok(ct) = HeaderValue::from_str(&mime) {
                h.insert(header::CONTENT_TYPE, ct);
            }
            let _ = HeaderValue::from_str(&synth_ms.to_string())
                .map(|v| h.insert(HeaderName::from_static("x-synthesis-ms"), v));
            let _ = HeaderValue::from_str(&format!("{seconds:.3}"))
                .map(|v| h.insert(HeaderName::from_static("x-audio-seconds"), v));
            let _ = HeaderValue::from_str(&format!("{rtf:.3}"))
                .map(|v| h.insert(HeaderName::from_static("x-rtf"), v));
            if let Some(secs) = secs_score {
                let _ = HeaderValue::from_str(&format!("{secs:.4}"))
                    .map(|v| h.insert(HeaderName::from_static("x-secs"), v));
            }
            h.extend(notices);
            resp
        }
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("Lỗi mã hoá audio: {e}")),
    }
}

#[derive(Deserialize)]
struct G2pRequest {
    #[serde(alias = "input")]
    text: String,
    #[serde(flatten)]
    opts: SynthOverrides,
}

async fn handle_g2p(State(state): State<ApiState>, Json(req): Json<G2pRequest>) -> Response {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Trường `text` không được để trống.");
    }
    let (params, _) = resolve_params(&state.meta, &req.opts);
    let prosody_label = params.prosody_mode.as_str();
    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::G2p {
            text,
            params,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
    }
    match reply_rx.await {
        Ok(Ok(chunks)) => {
            let items: Vec<Value> = chunks
                .into_iter()
                .map(|c| {
                    json!({
                        "normalized": c.normalized,
                        "phonemes": c.phonemes,
                        "syllables": c.syllables,
                        "frame_cap": c.frame_cap,
                        "token_ids": c.token_ids,
                        "context": c.context,
                        "emotion": c.emotion,
                        "steer_dose": c.steer_dose,
                        "style_weights": c.style_weights,
                        "varispeed": c.varispeed,
                        "acoustic": c.acoustic,
                        "gap_secs": c.gap_secs,
                    })
                })
                .collect();
            Json(json!({ "prosody": prosody_label, "chunks": items })).into_response()
        }
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(_) => err_json(StatusCode::INTERNAL_SERVER_ERROR, "Worker bị gián đoạn."),
    }
}

fn build_router(state: ApiState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/models/unload", post(handle_models_unload))
        .route("/v1/voices", get(handle_voices))
        .route("/v1/voices/clone", post(handle_voices_clone))
        .route("/v1/voices/{id}", get(handle_voice_get).delete(handle_voices_delete))
        .route("/v1/audio/speech", post(handle_audio_speech))
        .route("/v1/audio/clone", post(handle_audio_clone))
        .route("/v1/g2p", post(handle_g2p))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            cors_and_auth_middleware,
        ))
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    eprintln!("\nĐang tắt VieNeu HTTP server...");
}

pub async fn run_http_server(cfg: ServerConfig) -> Result<(), String> {
    let t_load = Instant::now();
    let mut engine = VieNeuEngine::load_variant_with_backend(
        &cfg.home,
        &cfg.variant,
        cfg.backend,
        cfg.threads,
        cfg.want_cuda,
    )?;
    apply_batch_config(
        &mut engine,
        cfg.max_batch_size,
        cfg.max_streams,
        cfg.use_cuda_graphs,
    );
    let load_ms = t_load.elapsed().as_millis();
    let model_loaded = Arc::new(AtomicBool::new(true));
    let batched_turbo_enabled = engine.is_batched_turbo_enabled();

    let meta = Arc::new(ServerMeta {
        model_name: engine.model_name(),
        backend_label: engine.backend_label.clone(),
        sample_rate: engine.sample_rate(),
        default_voice: engine
            .default_voice_name()
            .unwrap_or("Hải Đăng")
            .to_string(),
        preset_infos: engine.list_preset_voice_infos(),
        idle_timeout_secs: cfg.idle_timeout_secs,
        max_batch_size: engine.max_batch_size(),
        max_streams: engine.max_streams(),
        cuda_graphs: engine.use_cuda_graphs(),
        model_loaded: model_loaded.clone(),
        defaults: cfg.defaults.clone(),
        is_nano: engine.is_nano(),
    });
    let tx = spawn_engine_worker(
        engine,
        EngineReloadConfig {
            home: cfg.home.clone(),
            variant: cfg.variant.clone(),
            backend: cfg.backend,
            threads: cfg.threads,
            want_cuda: cfg.want_cuda,
            idle_timeout_secs: cfg.idle_timeout_secs,
            max_batch_size: cfg.max_batch_size,
            max_streams: cfg.max_streams,
            use_cuda_graphs: cfg.use_cuda_graphs,
        },
        model_loaded,
    );
    let state = ApiState {
        home: cfg.home.clone(),
        api_key: cfg.api_key.clone(),
        meta: meta.clone(),
        tx,
    };
    let app = build_router(state);

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .map_err(|e| format!("Địa chỉ bind `{}:{}` không hợp lệ: {e}", cfg.host, cfg.port))?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("Không mở được cổng {addr}: {e}"))?;

    println!(
        "VieNeu-TTS-Rust HTTP API v{} sẵn sàng tại http://{}",
        env!("CARGO_PKG_VERSION"),
        addr
    );
    println!(
        "  Model   : {} ({}) | load={} ms",
        meta.model_name, meta.backend_label, load_ms
    );
    if batched_turbo_enabled {
        println!(
            "  Batching: max_batch_size={} | max_streams={} | cuda_graphs={}",
            meta.max_batch_size, meta.max_streams, meta.cuda_graphs
        );
    }
    if cfg.idle_timeout_secs > 0 {
        println!(
            "  Idle RAM: tự giải phóng sau {}s nhàn rỗi (--idle-timeout 0 để giữ luôn)",
            cfg.idle_timeout_secs
        );
    } else {
        println!("  Idle RAM: tắt (--idle-timeout 0, giữ nóng model liên tục trong RAM/VRAM)");
    }
    println!(
        "  Voices  : {} preset + {} custom | Auth: {}",
        meta.preset_infos.len(),
        list_custom_voices(&cfg.home).len(),
        if cfg.api_key.is_some() {
            "Bearer API key"
        } else {
            "none (open)"
        }
    );
    println!("  Routes  : GET /health, GET /v1/models, POST /v1/models/unload, GET /v1/voices, GET|DELETE /v1/voices/{{id}}, POST /v1/voices/clone, POST /v1/audio/speech, POST /v1/audio/clone, POST /v1/g2p");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("Lỗi HTTP server: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request as HttpRequest;
    use vieneu_tts::VOICE_SAMPLE_RATE;

    struct TrackedEngine {
        drops: Arc<AtomicUsize>,
    }

    impl Drop for TrackedEngine {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn mock_state_with_tx(
        api_key: Option<String>,
        idle_timeout_secs: u64,
        model_loaded: Arc<AtomicBool>,
        tx: mpsc::Sender<EngineCmd>,
    ) -> ApiState {
        ApiState {
            home: std::env::temp_dir().join("vieneu-http-unit-test"),
            api_key,
            meta: Arc::new(ServerMeta {
                model_name: VOICE_MODEL.to_string(),
                backend_label: "Candle / CPU / FP32".to_string(),
                sample_rate: VOICE_SAMPLE_RATE,
                default_voice: "Hải Đăng".to_string(),
                preset_infos: vec![PresetVoiceInfo {
                    id: "hai_dang".to_string(),
                    name: "Hải Đăng".to_string(),
                    description: "Nam · Bắc · Phong cách tự nhiên".to_string(),
                    gender: "male".to_string(),
                    region: "Bắc".to_string(),
                    style: "tu_nhien".to_string(),
                    featured: Some(5),
                    aliases: vec!["Minh Quân Pro".to_string()],
                    code_frames: 68,
                    is_default: true,
                }],
                idle_timeout_secs,
                max_batch_size: 1,
                max_streams: 1,
                cuda_graphs: false,
                model_loaded,
                defaults: SynthOverrides::default(),
                is_nano: false,
            }),
            tx,
        }
    }

    fn mock_state(api_key: Option<String>) -> ApiState {
        let (tx, _rx) = mpsc::channel(4);
        mock_state_with_tx(api_key, 20, Arc::new(AtomicBool::new(true)), tx)
    }

    #[test]
    fn test_channel_stream_sink_accounting_backpressure_and_closed() {
        let (mut sink, mut rx, stats) = new_stream_channel();
        assert!(!sink.is_closed());
        assert_eq!(sink.buffered_bytes(), 0);

        assert_eq!(sink.try_send_bytes(vec![1, 2, 3, 4]), StreamSendStatus::Sent);
        assert_eq!(sink.buffered_bytes(), 4);
        assert_eq!(sink.try_send_bytes(vec![5; 6]), StreamSendStatus::Sent);
        assert_eq!(sink.buffered_bytes(), 10);

        for _ in 0..(STREAM_CHANNEL_CAPACITY - 2) {
            assert_eq!(sink.try_send_bytes(vec![0u8]), StreamSendStatus::Sent);
        }
        let full_bytes = 10 + (STREAM_CHANNEL_CAPACITY - 2);
        assert_eq!(sink.buffered_bytes(), full_bytes);
        assert_eq!(sink.try_send_bytes(vec![9, 8, 7]), StreamSendStatus::Full);
        assert_eq!(sink.buffered_bytes(), full_bytes);

        let first = rx.try_recv().unwrap();
        mark_stream_item_drained(&first, &stats);
        assert_eq!(sink.buffered_bytes(), full_bytes - 4);

        sink.send_error("boom".to_string());
        assert_eq!(sink.buffered_bytes(), full_bytes - 4);

        drop(rx);
        assert!(sink.is_closed());
        assert_eq!(sink.try_send_bytes(vec![1, 2]), StreamSendStatus::Closed);
        assert_eq!(sink.buffered_bytes(), full_bytes - 4);
    }

    #[test]
    fn test_request_knobs_override_server_defaults() {
        let mut state = mock_state(None);
        let meta = Arc::get_mut(&mut state.meta).unwrap();
        meta.defaults = SynthOverrides {
            temperature: Some(0.5),
            top_k: Some(40),
            seed: Some(7),
            ..Default::default()
        };
        let req: SpeechRequest = serde_json::from_str(
            r#"{"input":"x","voice":"alloy","top_k":10,"speed":1.5,"instructions":"calm"}"#,
        )
        .unwrap();
        let (p, seed) = resolve_params(&state.meta, &req.opts);
        assert!((p.temperature - 0.5).abs() < 1e-6, "server default kept");
        assert_eq!(p.top_k, 10, "request wins");
        assert!((p.nano_speed - 1.5).abs() < 1e-6, "speed applied on Turbo via WSOLA");
        assert_eq!(seed, Some(7));
        let notes = notice_headers(&state.meta, &req.opts, true);
        assert_eq!(notes.len(), 1, "speed is supported on Turbo; only buffered stream notice");

        // HTTP per-request `emotion_ref` must disable filesystem path probing, while
        // trusted server CLI defaults keep path access and can be cleared with "none".
        let req_path: SpeechRequest = serde_json::from_str(
            r#"{"input":"x","voice":"alloy","emotion_ref":"../secret.wav"}"#,
        )
        .unwrap();
        let (p_http, _) = resolve_params(&state.meta, &req_path.opts);
        assert_eq!(p_http.emotion_ref.as_deref(), Some("../secret.wav"));
        assert!(!p_http.emotion_ref_allow_paths, "HTTP request emotion_ref must block local paths");

        let meta = Arc::get_mut(&mut state.meta).unwrap();
        meta.defaults.emotion_ref = Some("server_default.wav".to_string());
        let req_none_override: SpeechRequest =
            serde_json::from_str(r#"{"input":"x","voice":"alloy"}"#).unwrap();
        let (p_def, _) = resolve_params(&state.meta, &req_none_override.opts);
        assert_eq!(p_def.emotion_ref.as_deref(), Some("server_default.wav"));
        assert!(p_def.emotion_ref_allow_paths, "trusted server default allows local paths");

        let req_clear: SpeechRequest =
            serde_json::from_str(r#"{"input":"x","voice":"alloy","emotion_ref":"none"}"#).unwrap();
        let (p_cleared, _) = resolve_params(&state.meta, &req_clear.opts);
        assert_eq!(p_cleared.emotion_ref, None);
        assert_eq!(
            p_cleared.prosody_mode,
            vieneu_tts::ProsodyMode::Auto,
            "HTTP speech defaults to prosody=auto"
        );

        // /v1/g2p accepts `text` or `input` + prosody/style/emotion overrides and defaults to auto
        let g2p_def: G2pRequest = serde_json::from_str(r#"{"text":"Xin chào?"}"#).unwrap();
        let (gp_def, _) = resolve_params(&state.meta, &g2p_def.opts);
        assert_eq!(gp_def.prosody_mode, vieneu_tts::ProsodyMode::Auto);

        let g2p_exp: G2pRequest = serde_json::from_str(
            r#"{"input":"Đã quá hai giờ sáng…","prosody":"expressive","style":"doc_truyen","emotion":"kinh_di"}"#,
        )
        .unwrap();
        let (gp_exp, _) = resolve_params(&state.meta, &g2p_exp.opts);
        assert_eq!(gp_exp.prosody_mode, vieneu_tts::ProsodyMode::Expressive);
        assert_eq!(gp_exp.style_override, vieneu_tts::StyleChoice::DocTruyen);
        assert_eq!(gp_exp.emotion_override, vieneu_tts::SpanEmotion::Horror);

        // /v1/audio/clone JSON accepts prosody/emotion/emotion_ref as well
        let clone_req: OneShotCloneJson = serde_json::from_str(
            r#"{"input":"Chào","audio_base64":"AAAA","prosody":"expressive","emotion":"vui","emotionRef":"adam_bua","cloneCandidates":1}"#,
        )
        .unwrap();
        let (cp, _) = resolve_params(&state.meta, &clone_req.opts);
        assert_eq!(cp.prosody_mode, vieneu_tts::ProsodyMode::Expressive);
        assert_eq!(cp.emotion_override, vieneu_tts::SpanEmotion::Happy);
        assert_eq!(cp.emotion_ref.as_deref(), Some("adam_bua"));
        assert_eq!(cp.clone_candidates, 1);
        assert!(!cp.emotion_ref_allow_paths);

        // Server default clone_candidates + SpeechRequest override & clamping + Nano notice header
        let meta = Arc::get_mut(&mut state.meta).unwrap();
        meta.defaults.clone_candidates = Some(2);
        let req_keep_cc: SpeechRequest =
            serde_json::from_str(r#"{"input":"x","voice":"alloy"}"#).unwrap();
        let (p_cc_def, _) = resolve_params(&state.meta, &req_keep_cc.opts);
        assert_eq!(p_cc_def.clone_candidates, 2);

        let req_clamp_lo: SpeechRequest =
            serde_json::from_str(r#"{"input":"x","voice":"alloy","clone_candidates":0}"#).unwrap();
        assert_eq!(resolve_params(&state.meta, &req_clamp_lo.opts).0.clone_candidates, 1);

        let req_clamp_hi: SpeechRequest =
            serde_json::from_str(r#"{"input":"x","voice":"alloy","cloneCandidates":9}"#).unwrap();
        assert_eq!(resolve_params(&state.meta, &req_clamp_hi.opts).0.clone_candidates, 4);
        assert!(notice_headers(&state.meta, &req_clamp_hi.opts, false).is_empty());

        let meta = Arc::get_mut(&mut state.meta).unwrap();
        meta.is_nano = true;
        let nano_notes = notice_headers(&state.meta, &req_clamp_hi.opts, false);
        assert_eq!(nano_notes.len(), 1);
        assert_eq!(nano_notes[0].0, HeaderName::from_static("x-vieneu-warning"));
        assert!(nano_notes[0].1.to_str().unwrap().contains("clone_candidates"));
    }

    #[test]
    fn test_sanitize_voice_id_blocks_traversal() {
        assert_eq!(sanitize_voice_id("my_voice-01").unwrap(), "my_voice-01");
        assert!(sanitize_voice_id("../secret").is_err());
        assert!(sanitize_voice_id("a/b").is_err());
        assert!(sanitize_voice_id("").is_err());
    }

    #[tokio::test]
    async fn test_http_router_health_models_and_auth() {
        use axum::body::to_bytes;
        use tower::ServiceExt;

        let app = build_router(mock_state(Some("secret-token".to_string())));

        // 1. /health works without Bearer token and exposes model_loaded + idle_timeout_secs
        let resp = app
            .clone()
            .oneshot(HttpRequest::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["status"], "ok");
        assert_eq!(val["sample_rate"], 48000);
        assert_eq!(val["model_loaded"], true);
        assert_eq!(val["idle_timeout_secs"], 20);
        assert_eq!(val["max_batch_size"], 1);
        assert_eq!(val["max_streams"], 1);
        assert_eq!(val["cuda_graphs"], false);

        // 2. /v1/models rejected without Bearer token
        let resp = app
            .clone()
            .oneshot(HttpRequest::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // 3. /v1/models succeeds with valid Bearer token
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/v1/models")
                    .header("Authorization", "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["object"], "list");
        assert!(val["data"].as_array().unwrap().len() >= 4);
    }

    #[tokio::test]
    async fn test_idle_timeout_auto_unload_and_reload_cycle() {
        enum MockCmd {
            Work(oneshot::Sender<usize>),
        }

        let loads = Arc::new(AtomicUsize::new(1));
        let drops = Arc::new(AtomicUsize::new(0));
        let loaded_flag = Arc::new(AtomicBool::new(true));
        let (tx, rx) = mpsc::channel::<MockCmd>(4);
        let (unload_tx, mut unload_rx) = mpsc::unbounded_channel::<()>();

        let loads_w = loads.clone();
        let drops_w = drops.clone();
        let flag_w = loaded_flag.clone();
        let handle = std::thread::spawn(move || {
            run_idle_loop(
                Some(TrackedEngine {
                    drops: drops_w.clone(),
                }),
                rx,
                Some(Duration::from_millis(80)),
                flag_w,
                move || {
                    let _ = unload_tx.send(());
                },
                move |slot, flag, cmd| match cmd {
                    MockCmd::Work(reply) => {
                        if slot.is_none() {
                            let n = loads_w.fetch_add(1, Ordering::SeqCst) + 1;
                            *slot = Some(TrackedEngine {
                                drops: drops_w.clone(),
                            });
                            flag.store(true, Ordering::Release);
                            let _ = reply.send(n);
                        } else {
                            let _ = reply.send(loads_w.load(Ordering::SeqCst));
                        }
                    }
                },
            );
        });

        assert!(loaded_flag.load(Ordering::Acquire));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Idle timeout fires -> automatically drops model
        tokio::time::timeout(Duration::from_secs(5), unload_rx.recv())
            .await
            .expect("idle auto-unload did not fire within 5s")
            .expect("unload notification channel closed");
        assert!(!loaded_flag.load(Ordering::Acquire));
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Next request transparently reloads model
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(MockCmd::Work(reply_tx)).await.unwrap();
        let load_num = reply_rx.await.unwrap();
        assert_eq!(load_num, 2);
        assert!(loaded_flag.load(Ordering::Acquire));

        // Second idle period drops model again
        tokio::time::timeout(Duration::from_secs(5), unload_rx.recv())
            .await
            .expect("second idle auto-unload did not fire within 5s")
            .expect("unload notification channel closed");
        assert!(!loaded_flag.load(Ordering::Acquire));
        assert_eq!(drops.load(Ordering::SeqCst), 2);

        drop(tx);
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn test_idle_timeout_zero_keeps_loaded_and_manual_unload_endpoint() {
        use axum::body::to_bytes;
        use tower::ServiceExt;

        let drops = Arc::new(AtomicUsize::new(0));
        let loaded_flag = Arc::new(AtomicBool::new(true));
        let (tx, rx) = mpsc::channel::<EngineCmd>(4);

        let drops_w = drops.clone();
        let flag_w = loaded_flag.clone();
        let handle = std::thread::spawn(move || {
            run_idle_loop(
                Some(TrackedEngine { drops: drops_w }),
                rx,
                None, // idle_timeout_secs == 0 disables auto-unload
                flag_w,
                || {},
                |slot, flag, cmd| {
                    if let EngineCmd::Unload { reply } = cmd {
                        let was_loaded = slot.take().is_some();
                        if was_loaded {
                            flag.store(false, Ordering::Release);
                        }
                        let _ = reply.send(was_loaded);
                    }
                },
            );
        });

        // With timeout=0 (None), engine stays loaded indefinitely
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(loaded_flag.load(Ordering::Acquire));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let app = build_router(mock_state_with_tx(None, 0, loaded_flag.clone(), tx));

        // First POST /v1/models/unload drops the model
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/v1/models/unload")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["unloaded"], true);
        assert_eq!(val["model_loaded"], false);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Second POST /v1/models/unload reports already unloaded
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/v1/models/unload")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["unloaded"], false);
        assert_eq!(val["model_loaded"], false);

        // GET /health reflects model_loaded=false and idle_timeout_secs=0
        let resp = app
            .oneshot(HttpRequest::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["model_loaded"], false);
        assert_eq!(val["idle_timeout_secs"], 0);

        handle.join().unwrap();
    }
}
