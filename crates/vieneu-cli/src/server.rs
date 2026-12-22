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
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};
use vieneu_tts::{
    BackendPreference, MAX_TARGET_SECONDS, MIN_TARGET_SECONDS, ModelVariant, NANO_MODEL_REPO,
    PresetVoiceInfo, SynthParams, VOICE_MODEL,
    VOICE_MODEL_ENHANCED, VieNeuEngine, VoiceProfile, WinJobObject, max_expected_frames,
    normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions, resolve_ffmpeg,
    syllable_count, trim_process_memory, vietnamese_to_slug, write_wav_pcm16_mono,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_BODY_BYTES: usize = 25 * 1024 * 1024; // 25 MB for audio uploads

const OPENAI_VOICE_ALIASES: &[(&str, &str)] = &[
    ("alloy", "Hải Đăng"),
    ("echo", "Minh Đức"),
    ("fable", "Thanh Bình"),
    ("onyx", "Đức Trí"),
    ("nova", "Ngọc Huyền"),
    ("shimmer", "Mai Anh"),
];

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
}

struct ServerMeta {
    model_name: String,
    backend_label: String,
    sample_rate: u32,
    default_voice: String,
    preset_infos: Vec<PresetVoiceInfo>,
    idle_timeout_secs: u64,
    model_loaded: Arc<AtomicBool>,
}

struct EngineReloadConfig {
    home: PathBuf,
    variant: ModelVariant,
    backend: BackendPreference,
    threads: usize,
    want_cuda: bool,
    idle_timeout_secs: u64,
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
        chunk_tx: mpsc::Sender<Result<Bytes, String>>,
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
        chunk_tx: mpsc::Sender<Result<Bytes, String>>,
    },
    G2p {
        text: String,
        max_chars: usize,
        reply: oneshot::Sender<Result<Vec<G2pChunkInfo>, String>>,
    },
    Unload {
        reply: oneshot::Sender<bool>,
    },
}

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
            // A panic inside one command must not end the worker: every later
            // request would then get 503 until the process restarts, and the
            // process itself stays up, so a supervisor would never notice. The
            // panicking request's reply sender is dropped with the unwind, so
            // its caller gets an error. The engine may have been left half
            // updated, so drop it; the next request loads a clean one.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch(&mut slot, &loaded_flag, cmd)
            }));
            if outcome.is_err() {
                eprintln!(
                    "[vieneu] Engine gặp lỗi nghiêm trọng (panic) khi xử lý một yêu cầu; đã huỷ yêu cầu đó và sẽ nạp lại model ở yêu cầu sau."
                );
                slot = None;
                trim_process_memory();
            }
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
        let eng = VieNeuEngine::load_variant_with_backend(
            &cfg.home,
            &cfg.variant,
            cfg.backend,
            cfg.threads,
            cfg.want_cuda,
        )?;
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

fn spawn_engine_worker(
    initial_engine: VieNeuEngine,
    reload_cfg: EngineReloadConfig,
    model_loaded: Arc<AtomicBool>,
) -> mpsc::Sender<EngineCmd> {
    let (tx, rx) = mpsc::channel::<EngineCmd>(32);
    let idle_timeout = (reload_cfg.idle_timeout_secs > 0)
        .then(|| Duration::from_secs(reload_cfg.idle_timeout_secs));
    std::thread::Builder::new()
        .name("vieneu-engine-worker".to_string())
        .spawn(move || {
            let idle_secs = reload_cfg.idle_timeout_secs;
            run_idle_loop(
                Some(initial_engine),
                rx,
                idle_timeout,
                model_loaded,
                move || {
                    eprintln!(
                        "[vieneu] Đã tự động giải phóng model khỏi RAM/VRAM sau {idle_secs}s nhàn rỗi."
                    );
                },
                move |slot, loaded_flag, cmd| match cmd {
                    EngineCmd::Unload { reply } => {
                        let was_loaded = slot.take().is_some();
                        if was_loaded {
                            loaded_flag.store(false, Ordering::Release);
                            trim_process_memory();
                            eprintln!(
                                "[vieneu] Đã giải phóng model khỏi RAM/VRAM theo yêu cầu API."
                            );
                        }
                        let _ = reply.send(was_loaded);
                    }
                    EngineCmd::SynthesizeBatch {
                        text,
                        voice,
                        custom_profile,
                        params,
                        seed,
                        reply,
                    } => {
                        let res = ensure_engine_loaded(slot, &reload_cfg, loaded_flag).and_then(
                            |engine| {
                                handle_batch(
                                    engine,
                                    &text,
                                    &voice,
                                    custom_profile.as_ref(),
                                    &params,
                                    seed,
                                )
                            },
                        );
                        let _ = reply.send(res);
                    }
                    EngineCmd::SynthesizeStream {
                        text,
                        voice,
                        custom_profile,
                        params,
                        seed,
                        wav_header,
                        chunk_tx,
                    } => match ensure_engine_loaded(slot, &reload_cfg, loaded_flag) {
                        Ok(engine) => handle_stream(
                            engine,
                            &text,
                            &voice,
                            custom_profile.as_ref(),
                            &params,
                            seed,
                            wav_header,
                            &chunk_tx,
                        ),
                        Err(e) => {
                            let _ = chunk_tx.blocking_send(Err(e));
                        }
                    },
                    EngineCmd::EnrollClone {
                        ref_path,
                        name,
                        denoise,
                        use_ref_codes,
                        reply,
                    } => {
                        let res = ensure_engine_loaded(slot, &reload_cfg, loaded_flag).and_then(
                            |engine| {
                                engine.enroll_voice_profile(
                                    &ref_path,
                                    &name,
                                    denoise,
                                    use_ref_codes,
                                )
                            },
                        );
                        let _ = std::fs::remove_file(&ref_path);
                        let _ = reply.send(res);
                    }
                    EngineCmd::OneShotClone {
                        ref_path,
                        text,
                        params,
                        seed,
                        reply,
                    } => {
                        let res = ensure_engine_loaded(slot, &reload_cfg, loaded_flag).and_then(
                            |engine| handle_oneshot_clone(engine, &ref_path, &text, &params, seed),
                        );
                        let _ = std::fs::remove_file(&ref_path);
                        let _ = reply.send(res);
                    }
                    EngineCmd::OneShotCloneStream {
                        ref_path,
                        text,
                        params,
                        seed,
                        wav_header,
                        chunk_tx,
                    } => {
                        match ensure_engine_loaded(slot, &reload_cfg, loaded_flag) {
                            Ok(engine) => handle_oneshot_clone_stream(
                                engine,
                                &ref_path,
                                &text,
                                &params,
                                seed,
                                wav_header,
                                &chunk_tx,
                            ),
                            Err(e) => {
                                let _ = chunk_tx.blocking_send(Err(e));
                            }
                        }
                        let _ = std::fs::remove_file(&ref_path);
                    }
                    EngineCmd::G2p {
                        text,
                        max_chars,
                        reply,
                    } => {
                        let res = ensure_engine_loaded(slot, &reload_cfg, loaded_flag).map(
                            |engine| {
                                let (chunks, _) = normalize_to_chunks_v3_with_gaps(
                                    engine.g2p(),
                                    &text,
                                    max_chars,
                                    20,
                                );
                                chunks
                                    .into_iter()
                                    .map(|normalized| {
                                        let phonemes = phonemize_text_with_emotions(
                                            engine.g2p(),
                                            &normalized,
                                        );
                                        let syllables = syllable_count(&phonemes);
                                        let frame_cap = max_expected_frames(&phonemes);
                                        let token_ids = engine.encode_phonemes(&phonemes);
                                        G2pChunkInfo {
                                            normalized,
                                            phonemes,
                                            syllables,
                                            frame_cap,
                                            token_ids,
                                        }
                                    })
                                    .collect()
                            },
                        );
                        let _ = reply.send(res);
                    }
                },
            );
        })
        .expect("failed to spawn VieNeu engine worker thread");
    tx
}

fn map_openai_alias(voice: &str) -> &str {
    for &(alias, mapped) in OPENAI_VOICE_ALIASES {
        if voice.eq_ignore_ascii_case(alias) {
            return mapped;
        }
    }
    voice
}

fn resolve_emb_and_codes(
    engine: &VieNeuEngine,
    voice: &str,
    custom_profile: Option<&VoiceProfile>,
) -> Result<(Vec<f32>, Option<Vec<Vec<i64>>>, Option<Vec<Vec<f32>>>, bool), String> {
    if let Some(p) = custom_profile {
        return Ok((
            p.speaker_emb.clone(),
            p.codes.clone(),
            p.nano_style.clone(),
            true,
        ));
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
    Ok((
        preset.speaker_emb.clone(),
        preset.codes.clone(),
        preset.nano_style.clone(),
        false,
    ))
}

fn normalize_peak(samples: &mut [f32]) {
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 0.98 {
        let scale = 0.98 / peak;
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
    let (spk_emb, ref_codes, nano_style, is_cloning) =
        resolve_emb_and_codes(engine, voice, custom_profile)?;
    let sr = engine.sample_rate();
    let mut rng = make_rng(seed);
    let started = Instant::now();
    let mut wav = engine.infer_text_with_voice(
        text,
        &spk_emb,
        ref_codes.as_deref(),
        nano_style.as_deref(),
        params,
        is_cloning,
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
    chunk_tx: &mpsc::Sender<Result<Bytes, String>>,
) {
    let (spk_emb, ref_codes, nano_style, _) =
        match resolve_emb_and_codes(engine, voice, custom_profile) {
            Ok(v) => v,
            Err(e) => {
                let _ = chunk_tx.blocking_send(Err(e));
                return;
            }
        };
    let sr = engine.sample_rate();
    if wav_header {
        let hdr = streaming_wav_header(sr);
        if chunk_tx.blocking_send(Ok(Bytes::copy_from_slice(&hdr))).is_err() {
            return;
        }
    }
    let mut rng = make_rng(seed);
    let res = engine.infer_stream_text_with_voice(
        text,
        &spk_emb,
        ref_codes.as_deref(),
        nano_style.as_deref(),
        params,
        &mut rng,
        |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            let pcm = samples_to_pcm16_bytes(chunk);
            chunk_tx
                .blocking_send(Ok(Bytes::from(pcm)))
                .map_err(|_| "Client disconnected".to_string())
        },
    );
    if let Err(e) = res {
        let _ = chunk_tx.blocking_send(Err(e));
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
    let raw_ref_emb = engine
        .last_raw_reference_emb()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| profile.speaker_emb.clone());
    let mut rng = make_rng(seed);
    let started = Instant::now();
    let mut wav = engine.infer_text_with_voice(
        text,
        &profile.speaker_emb,
        profile.codes.as_deref(),
        profile.nano_style.as_deref(),
        params,
        true,
        &mut rng,
    )?;
    let synth_ms = started.elapsed().as_millis() as u64;
    normalize_peak(&mut wav);
    let secs_score = engine
        .measure_similarity_to_emb(&wav, sr, &raw_ref_emb)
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
    chunk_tx: &mpsc::Sender<Result<Bytes, String>>,
) {
    let profile = match engine.enroll_voice_profile(
        ref_path,
        "http-oneshot-stream",
        params.denoise,
        params.use_ref_codes,
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = chunk_tx.blocking_send(Err(e));
            return;
        }
    };
    let sr = engine.sample_rate();
    if wav_header {
        let hdr = streaming_wav_header(sr);
        if chunk_tx.blocking_send(Ok(Bytes::copy_from_slice(&hdr))).is_err() {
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
            chunk_tx
                .blocking_send(Ok(Bytes::from(pcm)))
                .map_err(|_| "Client disconnected".to_string())
        },
    );
    if let Err(e) = res {
        let _ = chunk_tx.blocking_send(Err(e));
    }
}

// ============================================================================
// Custom Voice Profile Storage (`<home>/voices/<slug>.json`)
// ============================================================================

pub fn voices_dir(home: &Path) -> PathBuf {
    home.join("voices")
}

pub fn sanitize_voice_id(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err("`id` giọng phải có độ dài từ 1–64 ký tự.".to_string());
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("`id` giọng chỉ được chứa chữ cái ASCII, số, `-` và `_`.".to_string());
    }
    Ok(trimmed.to_string())
}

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
    let id = sanitize_voice_id(voice).ok()?;
    let path = voices_dir(home).join(format!("{id}.json"));
    if !path.is_file() {
        return None;
    }
    VoiceProfile::load_from_file(&path).ok()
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
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    max_chars: Option<usize>,
    seed: Option<u64>,
    /// OpenAI-compatible speaking rate (OpenAI accepts 0.25–4.0; clamped to 0.5–2.0 here).
    speed: Option<f32>,
    /// Extension: fit the audio to exactly this many seconds (batch only).
    duration: Option<f32>,
}

/// Applies `speed` and the `duration` extension to `p`.
fn apply_speed_fields(
    p: &mut SynthParams,
    speed: Option<f32>,
    duration: Option<f32>,
    streaming: bool,
) -> Result<(), String> {
    if let Some(s) = speed {
        if !s.is_finite() || s <= 0.0 {
            return Err("`speed` phải là số dương.".to_string());
        }
        p.speed = vieneu_tts::tempo::clamp_speed(s);
    }
    if let Some(d) = duration {
        if streaming {
            return Err("`duration` không dùng được cùng `stream` (cần cả câu để căn độ dài).".to_string());
        }
        if !d.is_finite() || !(MIN_TARGET_SECONDS..=MAX_TARGET_SECONDS).contains(&d) {
            return Err(format!(
                "`duration` phải trong khoảng {MIN_TARGET_SECONDS}–{MAX_TARGET_SECONDS} giây."
            ));
        }
        p.target_seconds = Some(d);
    }
    Ok(())
}

fn build_params(
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    max_chars: Option<usize>,
    denoise: Option<bool>,
    use_ref_codes: Option<bool>,
) -> SynthParams {
    let mut p = SynthParams::default();
    if let Some(v) = temperature {
        p.temperature = v.clamp(0.0, 1.5);
    }
    if let Some(v) = top_k {
        p.top_k = v.min(100);
    }
    if let Some(v) = top_p {
        p.top_p = v.clamp(0.1, 1.0);
    }
    if let Some(v) = repetition_penalty {
        p.repetition_penalty = v.clamp(1.0, 2.0);
    }
    if let Some(v) = max_chars {
        p.max_chars = v.clamp(60, 400);
    }
    if let Some(v) = denoise {
        p.denoise = v;
    }
    if let Some(v) = use_ref_codes {
        p.use_ref_codes = v;
    }
    p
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
    let mut params = build_params(
        req.temperature,
        req.top_k,
        req.top_p,
        req.repetition_penalty,
        req.max_chars,
        None,
        None,
    );
    let want_stream = req.stream.unwrap_or(false) || format == "pcm";
    if let Err(e) = apply_speed_fields(&mut params, req.speed, req.duration, want_stream) {
        return err_json(StatusCode::BAD_REQUEST, e);
    }

    if want_stream && (format == "wav" || format == "pcm") {
        let wav_header = format == "wav";
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Bytes, String>>(16);
        let cmd = EngineCmd::SynthesizeStream {
            text,
            voice,
            custom_profile,
            params,
            seed: req.seed,
            wav_header,
            chunk_tx,
        };
        if state.tx.send(cmd).await.is_err() {
            return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
        }
        let byte_stream = stream::unfold(chunk_rx, |mut rx| async move {
            let item = rx.recv().await?;
            let mapped = item.map_err(std::io::Error::other);
            Some((mapped, rx))
        });
        let content_type = if wav_header {
            "audio/wav".to_string()
        } else {
            format!(
                "audio/pcm; rate={}; encoding=signed-int; bits=16; channels=1",
                state.meta.sample_rate
            )
        };
        let mut resp = Response::new(Body::from_stream(byte_stream));
        if let Ok(ct) = HeaderValue::from_str(&content_type) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        if let Ok(val) = HeaderValue::from_str(&state.meta.backend_label) {
            resp.headers_mut()
                .insert(HeaderName::from_static("x-backend"), val);
        }
        return resp;
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::SynthesizeBatch {
            text,
            voice,
            custom_profile,
            params,
            seed: req.seed,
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
    denoise: Option<bool>,
    use_ref_codes: Option<bool>,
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

    let (name, id_opt, audio_bytes, ext_hint, denoise, use_ref_codes) =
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
            let mut denoise = true;
            let mut use_ref_codes = true;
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
                    "denoise" => {
                        if let Ok(t) = field.text().await {
                            denoise = !matches!(t.trim().to_ascii_lowercase().as_str(), "false" | "0");
                        }
                    }
                    "use_ref_codes" => {
                        if let Ok(t) = field.text().await {
                            use_ref_codes =
                                !matches!(t.trim().to_ascii_lowercase().as_str(), "false" | "0");
                        }
                    }
                    "audio" | "file" => {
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
                    _ => {}
                }
            }
            (name, id_opt, audio_bytes, ext_hint, denoise, use_ref_codes)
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
                parsed.denoise.unwrap_or(true),
                parsed.use_ref_codes.unwrap_or(true),
            )
        };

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
    denoise: Option<bool>,
    use_ref_codes: Option<bool>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    speed: Option<f32>,
    duration: Option<f32>,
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

    let (text, audio_bytes, ext_hint, format, want_stream, params, seed) =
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
            let mut denoise = None;
            let mut use_ref_codes = None;
            let mut seed = None;
            let mut speed: Option<f32> = None;
            let mut duration: Option<f32> = None;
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
                    "denoise" => {
                        if let Ok(t) = field.text().await {
                            denoise = Some(!matches!(t.trim().to_ascii_lowercase().as_str(), "false" | "0"));
                        }
                    }
                    "use_ref_codes" => {
                        if let Ok(t) = field.text().await {
                            use_ref_codes =
                                Some(!matches!(t.trim().to_ascii_lowercase().as_str(), "false" | "0"));
                        }
                    }
                    "seed" => {
                        if let Ok(t) = field.text().await {
                            seed = t.trim().parse::<u64>().ok();
                        }
                    }
                    "speed" | "duration" => {
                        if let Ok(t) = field.text().await {
                            let Ok(v) = t.trim().parse::<f32>() else {
                                return err_json(StatusCode::BAD_REQUEST, format!("`{fname}` phải là số."));
                            };
                            if fname == "speed" { speed = Some(v) } else { duration = Some(v) }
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
                    _ => {}
                }
            }
            let mut params = build_params(None, None, None, None, None, denoise, use_ref_codes);
            if let Err(e) = apply_speed_fields(&mut params, speed, duration, stream_flag || format == "pcm") {
                return err_json(StatusCode::BAD_REQUEST, e);
            }
            (text, audio_bytes, ext_hint, format, stream_flag, params, seed)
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
            let mut params = build_params(
                parsed.temperature,
                parsed.top_k,
                parsed.top_p,
                parsed.repetition_penalty,
                None,
                parsed.denoise,
                parsed.use_ref_codes,
            );
            let one_shot_stream = parsed.stream.unwrap_or(false)
                || parsed.response_format.as_deref().map(str::trim) == Some("pcm");
            if let Err(e) = apply_speed_fields(&mut params, parsed.speed, parsed.duration, one_shot_stream) {
                return err_json(StatusCode::BAD_REQUEST, e);
            }
            (
                parsed.input.trim().to_string(),
                decoded,
                "wav".to_string(),
                parsed
                    .response_format
                    .unwrap_or_else(|| "wav".to_string())
                    .to_ascii_lowercase(),
                parsed.stream.unwrap_or(false),
                params,
                parsed.seed,
            )
        };

    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Thiếu trường `input` (văn bản cần đọc).");
    }
    let ref_path = match write_temp_audio(&audio_bytes, &ext_hint).await {
        Ok(p) => p,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };

    if (want_stream || format == "pcm") && (format == "wav" || format == "pcm") {
        let wav_header = format == "wav";
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Bytes, String>>(16);
        let cmd = EngineCmd::OneShotCloneStream {
            ref_path,
            text,
            params,
            seed,
            wav_header,
            chunk_tx,
        };
        if state.tx.send(cmd).await.is_err() {
            return err_json(StatusCode::SERVICE_UNAVAILABLE, "Engine worker đang dừng.");
        }
        let byte_stream = stream::unfold(chunk_rx, |mut rx| async move {
            let item = rx.recv().await?;
            let mapped = item.map_err(std::io::Error::other);
            Some((mapped, rx))
        });
        let content_type = if wav_header {
            "audio/wav".to_string()
        } else {
            format!(
                "audio/pcm; rate={}; encoding=signed-int; bits=16; channels=1",
                state.meta.sample_rate
            )
        };
        let mut resp = Response::new(Body::from_stream(byte_stream));
        if let Ok(ct) = HeaderValue::from_str(&content_type) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        return resp;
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
            resp
        }
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("Lỗi mã hoá audio: {e}")),
    }
}

#[derive(Deserialize)]
struct G2pRequest {
    text: String,
    max_chars: Option<usize>,
}

async fn handle_g2p(State(state): State<ApiState>, Json(req): Json<G2pRequest>) -> Response {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "Trường `text` không được để trống.");
    }
    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(EngineCmd::G2p {
            text,
            max_chars: req.max_chars.unwrap_or(180).clamp(60, 400),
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
                    })
                })
                .collect();
            Json(json!({ "chunks": items })).into_response()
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
    let engine = VieNeuEngine::load_variant_with_backend(
        &cfg.home,
        &cfg.variant,
        cfg.backend,
        cfg.threads,
        cfg.want_cuda,
    )?;
    let load_ms = t_load.elapsed().as_millis();
    let model_loaded = Arc::new(AtomicBool::new(true));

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
        model_loaded: model_loaded.clone(),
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
    use std::sync::atomic::AtomicUsize;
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
                model_loaded,
            }),
            tx,
        }
    }

    fn mock_state(api_key: Option<String>) -> ApiState {
        let (tx, _rx) = mpsc::channel(4);
        mock_state_with_tx(api_key, 20, Arc::new(AtomicBool::new(true)), tx)
    }

    #[test]
    fn test_sanitize_voice_id_blocks_traversal() {
        assert_eq!(sanitize_voice_id("my_voice-01").unwrap(), "my_voice-01");
        assert!(sanitize_voice_id("../secret").is_err());
        assert!(sanitize_voice_id("a/b").is_err());
        assert!(sanitize_voice_id("").is_err());
    }

    fn speech_request(body: Value) -> HttpRequest<Body> {
        HttpRequest::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("Content-Type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn test_speech_passes_speed_and_duration_to_engine() {
        use tower::ServiceExt;
        let (tx, mut rx) = mpsc::channel(4);
        let app = build_router(mock_state_with_tx(None, 20, Arc::new(AtomicBool::new(true)), tx));
        let req = speech_request(json!({"input": "Xin chào", "speed": 1.5, "duration": 2.5}));
        let handle = tokio::spawn(async move { app.oneshot(req).await.unwrap() });
        match rx.recv().await.expect("engine command") {
            EngineCmd::SynthesizeBatch { params, .. } => {
                assert_eq!(params.speed, 1.5);
                assert_eq!(params.target_seconds, Some(2.5));
            }
            _ => panic!("expected SynthesizeBatch"),
        }
        handle.abort();
    }

    #[tokio::test]
    async fn test_speech_clamps_openai_speed_range() {
        use tower::ServiceExt;
        let (tx, mut rx) = mpsc::channel(4);
        let app = build_router(mock_state_with_tx(None, 20, Arc::new(AtomicBool::new(true)), tx));
        let req = speech_request(json!({"input": "Xin chào", "speed": 4.0}));
        let handle = tokio::spawn(async move { app.oneshot(req).await.unwrap() });
        match rx.recv().await.expect("engine command") {
            EngineCmd::SynthesizeBatch { params, .. } => assert_eq!(params.speed, 2.0),
            _ => panic!("expected SynthesizeBatch"),
        }
        handle.abort();
    }

    #[tokio::test]
    async fn test_speech_rejects_bad_duration_requests() {
        use tower::ServiceExt;
        for body in [
            json!({"input": "Xin chào", "duration": 2.0, "stream": true}),
            json!({"input": "Xin chào", "duration": 0.05}),
            json!({"input": "Xin chào", "duration": 500.0}),
        ] {
            let resp = build_router(mock_state(None)).oneshot(speech_request(body.clone())).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
        }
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
    async fn test_idle_loop_survives_a_panicking_command() {
        // A panic while serving one request (e.g. inside a third-party regex)
        // must fail only that request: the worker keeps serving later ones,
        // with the possibly half-updated engine dropped so it reloads clean.
        enum MockCmd {
            Boom,
            Work(oneshot::Sender<usize>),
        }

        let loads = Arc::new(AtomicUsize::new(1));
        let drops = Arc::new(AtomicUsize::new(0));
        let loaded_flag = Arc::new(AtomicBool::new(true));
        let (tx, rx) = mpsc::channel::<MockCmd>(4);

        let loads_w = loads.clone();
        let drops_w = drops.clone();
        let flag_w = loaded_flag.clone();
        let handle = std::thread::spawn(move || {
            run_idle_loop(
                Some(TrackedEngine {
                    drops: drops_w.clone(),
                }),
                rx,
                None,
                flag_w,
                || {},
                move |slot, flag, cmd| match cmd {
                    MockCmd::Boom => panic!("simulated engine panic"),
                    MockCmd::Work(reply) => {
                        if slot.is_none() {
                            loads_w.fetch_add(1, Ordering::SeqCst);
                            *slot = Some(TrackedEngine {
                                drops: drops_w.clone(),
                            });
                            flag.store(true, Ordering::Release);
                        }
                        let _ = reply.send(loads_w.load(Ordering::SeqCst));
                    }
                },
            );
        });

        tx.send(MockCmd::Boom).await.unwrap();
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(MockCmd::Work(reply_tx)).await.unwrap();
        let load_num = tokio::time::timeout(Duration::from_secs(5), reply_rx)
            .await
            .expect("worker did not answer after a panic")
            .expect("worker died after a panic");
        assert_eq!(load_num, 2, "engine should be reloaded after the panic");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(loaded_flag.load(Ordering::Acquire));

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
