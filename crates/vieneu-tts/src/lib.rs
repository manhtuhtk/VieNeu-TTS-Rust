//! # `vieneu-tts` — Standalone Multi-Backend Pure-Rust VieNeu-TTS Engine
//!
//! 100% Python-free Vietnamese & bilingual Text-to-Speech and Zero-Shot Voice Cloning:
//! - **Pure-Rust `Candle` backend (default)**: native `.safetensors` (FP32 / CUDA BF16 / Metal FP16)
//!   and single-file packed `audiocpp` `.gguf` (`Q8_0` 179 MB) for `VieNeu-TTS-v3-Turbo` +
//!   `MOSS-Audio-Tokenizer-Nano` (48 kHz batch, streaming `decode_step`, and RVQ encoder) with
//!   **zero ONNX Runtime required** for preset & saved-voice TTS.
//! - **Dynamic ONNX Runtime (`ort` `load-dynamic`)**: full `v3-Turbo` ONNX (`onnx_update/` &
//!   `onnx_int8/`), `VieNeu-TTS-v3-Nano` (48M-param 24 kHz flow-matching CPU model), and
//!   zero-shot voice cloning (`speaker_encoder.onnx` + `denoiser.onnx`).

pub mod audiocpp_gguf;
pub mod batched_turbo;
pub mod candle_moss;
pub mod candle_v3_turbo;
pub mod cuda_graph_runner;
pub mod demucs;
pub mod emotion_steer;
pub mod engine;
pub mod fast_f32;
pub mod nano_ort;
pub mod ort_runtime;
pub mod prof;
pub mod prosody;
pub mod synth_opts;
pub mod turbo_stream_scheduler;
pub mod wsola;

pub use candle_v3_turbo::{candle_compiled_accelerators, candle_has_compiled_gpu};
pub use fast_f32::{MAX_AUTO_KERNEL_THREADS, auto_candle_threads, host_simd_label};
pub use prosody::{
    AcousticProfile, AcousticShaper, ProsodyChunk, ProsodyMode, SpanEmotion, StyleChoice,
    apply_acoustic_profile, neural_emotion_token, plan_prosody_chunks,
};
pub use turbo_stream_scheduler::{
    STREAM_CODEC_HOP_FRAMES, STREAM_HARD_CAP_BYTES, STREAM_HWM_BYTES, STREAM_LEADIN_FRAMES,
    STREAM_LWM_BYTES, STREAM_MAX_ADMIT_PER_TICK, STREAM_STALL_TIMEOUT_MS, StreamChunkSink,
    StreamChunkSpec, StreamJobRequest, StreamSendStatus, TurboStreamScheduler,
    samples_to_pcm16_bytes, streaming_wav_header,
};
pub use wsola::{WsolaStream, is_unity_speed, time_stretch_wsola};
pub use synth_opts::{
    OPENAI_VOICE_ALIASES, SynthOverrides, load_saved_voice, map_openai_voice_alias, sanitize_voice_id,
    voices_dir,
};
pub use engine::{
    AdaptiveDenoiseAction, BackendPreference, BatchQuantumHandle, BatchUtteranceReq,
    CODEC_CANDLE_REPO, CODEC_REPO, CODEC_REVISION, CODEC_SAMPLES_PER_FRAME,
    DEFAULT_CLONE_CANDIDATES, DEFAULT_GPU_MAX_BATCH_SIZE, DEFAULT_GPU_MAX_STREAMS,
    DEFAULT_IDLE_TIMEOUT_SECS, DownloadOptions, ENCODER_PAD_CODE, GapKind, ModelVariant,
    NativeVieNeuEngine, ORT_LINUX_COMPAT_VERSION, ORT_MACOS_COMPAT_VERSION,
    ORT_MACOS_X86_64_VERSION, ORT_RELEASE_VERSION, OrtDownloadFlavor, PresetVoice,
    PresetVoiceInfo, SeaG2pPipeline, SynthParams, VOICE_ENHANCED_REVISION, VOICE_MODEL,
    VOICE_MODEL_ENHANCED, VOICE_REVISION, VOICE_SAMPLE_RATE, VieNeuEngine, VieNeuTokenizer,
    VoiceProfile, apply_punc_norm, cosine_similarity, decide_adaptive_denoise,
    default_base_checkpoint_dir, default_codec_dir, default_enhanced_checkpoint_dir,
    default_nano_checkpoint_dir, default_q8_gguf_path, download_models,
    download_models_with_options, has_standalone_voice_assets, is_variant_ready,
    load_preset_voice_catalog, load_preset_voice_catalog_for_variant,
    load_preset_voice_infos_from_file, max_expected_frames, normalize_to_chunks_v3_with_gaps,
    pack_sentences_into_chunks, pad_to_codec_frame, phonemize_text_with_emotions,
    read_wav_any_mono_f32, resample_sinc_mono, resolve_nano_voices_json,
    resolve_preset_voices_json, resolve_sea_g2p_dict, run_worker_stdio, run_worker_stdio_with_config, WorkerOptions,
    run_worker_stdio_with_idle_timeout, run_worker_stdio_with_options, split_into_sentences,
    strip_encoder_pad_frame, syllable_count, variant_sample_rate, vietnamese_to_slug,
    write_wav_pcm16_mono,
};
pub use nano_ort::{NANO_MODEL_REPO, NANO_SAMPLE_RATE, VOICES_NANO_FALLBACK_URL};
pub use ort_runtime::{
    KaldiWindow, WinJobObject, build_ort_session_device, configure_candle_threads, cpu_threads,
    detect_installed_cuda_major, detect_linux_glibc_version, detect_macos_version,
    detect_music_prob_16k_sync, detect_system_memory_mb, format_base_env_warnings,
    format_gpu_fallback_warning, get_ort_env, has_cuda_onnx_provider, kaldi_fbank,
    linux_supports_ort_1_31, macos_supports_coreml_14_4, parse_device_preference_str,
    parse_glibc_version_str, parse_macos_version_str, preclean_models_dir,
    resolve_default_want_gpu_from_env, resolve_ffmpeg, resolve_home, resolve_onnxruntime_dll,
    resolve_onnxruntime_lib, trim_process_memory,
};
