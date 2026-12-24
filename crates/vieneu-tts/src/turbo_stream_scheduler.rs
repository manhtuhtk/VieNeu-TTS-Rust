//! Continuous stream scheduler for concurrent pure-Rust `v3-Turbo` streaming over a shared
//! `FusedFrameState` (`B = max_streams`) and right-aligned `MossBatchedStreamPool`.
//!
//! Architecture per [`TurboStreamScheduler::tick`]:
//! 1. Sweep disconnected or stalled/hard-capped active slots and paused continuations; unpause
//!    continuations whose buffered backlog drained to `<= STREAM_LWM_BYTES` ahead of new jobs.
//! 2. Admit & left-padded batch-prefill newcomers (`NeedsPrefill` + `pending_new`) up to free
//!    slots and `STREAM_MAX_ADMIT_PER_TICK`, writing each newcomer directly into its persistent
//!    slot row via `narrow(0, slot, 1)?.slice_set(..., 2, 0)?`.
//! 3. Execute one graph-safe decode frame (`step_once_bucket(..., write_all_codes = false)`)
//!    across all `max_streams` slots and pull `latest_codes` + `done_b` D2H (`1,040 B` at `B=16`).
//! 4. Run dynamic-active `MossAudioCodec::decode_step_batch` for slots reaching the cadence hop
//!    (`STREAM_CODEC_HOP_FRAMES`), initial lead-in (`leadin_frames`), or EOS/cap completion; push
//!    through per-chunk [`ChunkDspPipeline`] (`LeadGate` -> `micro_fade_in` -> `VarispeedStream`
//!    -> `WsolaStream` -> `AcousticShaper` -> inter-chunk pause padding -> PCM16).

use candle_core::{DType, Tensor};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::VecDeque;

use crate::batched_turbo::{
    BatchedRowSampling, BatchedTurboRunner, FusedFrameState, GPU_RAND_RING_LEN,
};
use crate::candle_moss::{MossAudioCodec, MossBatchedStreamPool};
use crate::candle_v3_turbo::CandleV3Turbo;
use crate::engine::{LeadGate, micro_fade_in, pause_pad_samples};
use crate::prosody::{AcousticProfile, AcousticShaper, VarispeedStream};
use crate::wsola::WsolaStream;

pub const STREAM_HWM_BYTES: usize = 4 * 1024 * 1024;
pub const STREAM_LWM_BYTES: usize = 2 * 1024 * 1024;
pub const STREAM_HARD_CAP_BYTES: usize = 16 * 1024 * 1024;
pub const STREAM_STALL_TIMEOUT_MS: u64 = 60_000;
pub const STREAM_CODEC_HOP_FRAMES: usize = 4;
pub const STREAM_LEADIN_FRAMES: usize = 2;
pub const STREAM_MAX_ADMIT_PER_TICK: usize = 8;

/// Result of attempting to enqueue encoded bytes onto a [`StreamChunkSink`] without blocking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamSendStatus {
    Sent,
    Full,
    Closed,
}

/// Zero-dependency non-blocking sink implemented by HTTP SSE/audio streams (over
/// `tokio::sync::mpsc::Sender<Result<Bytes, String>>`) and unit tests.
pub trait StreamChunkSink: Send {
    fn is_closed(&self) -> bool;
    fn buffered_bytes(&self) -> usize;
    fn last_drain_age_ms(&self) -> u64;
    fn try_send_bytes(&mut self, data: Vec<u8>) -> StreamSendStatus;
    /// Optional direct `f32` sample fast-path for in-process callers (`infer_stream_text_with_voice`);
    /// returns `None` by default so byte sinks receive PCM16 via `try_send_bytes`.
    fn try_send_f32(&mut self, _samples: &[f32]) -> Option<StreamSendStatus> {
        None
    }
    fn send_error(&mut self, err: String);
}

/// Pre-planned prosody chunk ready for admission into [`TurboStreamScheduler`].
#[derive(Debug, Clone)]
pub struct StreamChunkSpec {
    pub rows: Vec<Vec<i64>>,
    /// Raw speaker embedding (`spk_dim`, typically 192-d) projected via
    /// `DeviceTurboHeads::project_speaker_anchor` before prefill.
    pub anchor_f32: Option<Vec<f32>>,
    pub style_weights: [f32; 3],
    /// `true` when speaker embedding was moved by emotion steering or `--emotion-ref`.
    pub moved_emb: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub min_frames: usize,
    pub max_frames: usize,
    pub varispeed: f32,
    pub chunk_speed: f32,
    pub acoustic: AcousticProfile,
    /// `post_gap_secs * pause_scale` carried from chunk `ci - 1` (`0.0` for `ci == 0`).
    pub prev_post_gap_secs: f64,
}

/// Full multi-chunk streaming synthesis job submitted to [`TurboStreamScheduler`].
pub struct StreamJobRequest {
    pub chunks: Vec<StreamChunkSpec>,
    pub sample_rate: u32,
    pub wav_header: bool,
    pub seed: Option<u64>,
    pub sink: Box<dyn StreamChunkSink>,
}

/// Generates a 44-byte streaming RIFF/WAVE header (PCM16 mono, unknown length `0xFFFF_FFFF`),
/// matching `server.rs::streaming_wav_header`.
pub fn streaming_wav_header(sample_rate: u32) -> [u8; 44] {
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&(sample_rate.saturating_mul(2)).to_le_bytes());
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes());
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    hdr
}

/// Converts mono `f32` audio samples to little-endian PCM16 bytes identically to
/// `server.rs::samples_to_pcm16_bytes`.
pub fn samples_to_pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-0.98, 0.98) * 32767.0).clamp(-32768.0, 32767.0) as i16;
        pcm.extend_from_slice(&q.to_le_bytes());
    }
    pcm
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SinkAbort {
    Closed,
    Stalled,
}

fn sink_is_stalled(sink: &dyn StreamChunkSink, pending_bytes: usize) -> bool {
    let buffered = sink.buffered_bytes().saturating_add(pending_bytes);
    buffered >= STREAM_HARD_CAP_BYTES
        || (buffered > 0 && sink.last_drain_age_ms() > STREAM_STALL_TIMEOUT_MS)
}

fn flush_pending_bytes(
    pending: &mut VecDeque<Vec<u8>>,
    pending_bytes: &mut usize,
    sink: &mut dyn StreamChunkSink,
) -> Result<(), SinkAbort> {
    if sink.is_closed() {
        return Err(SinkAbort::Closed);
    }
    while let Some(front) = pending.pop_front() {
        let len = front.len();
        match sink.try_send_bytes(front.clone()) {
            StreamSendStatus::Sent => {
                *pending_bytes = pending_bytes.saturating_sub(len);
            }
            StreamSendStatus::Full => {
                pending.push_front(front);
                if sink_is_stalled(sink, *pending_bytes) {
                    sink.send_error("Client read timeout".to_string());
                    return Err(SinkAbort::Stalled);
                }
                return Ok(());
            }
            StreamSendStatus::Closed => {
                return Err(SinkAbort::Closed);
            }
        }
    }
    if sink_is_stalled(sink, *pending_bytes) {
        sink.send_error("Client read timeout".to_string());
        return Err(SinkAbort::Stalled);
    }
    Ok(())
}

fn emit_bytes(
    data: Vec<u8>,
    pending: &mut VecDeque<Vec<u8>>,
    pending_bytes: &mut usize,
    sink: &mut dyn StreamChunkSink,
) -> Result<(), SinkAbort> {
    if data.is_empty() {
        return Ok(());
    }
    flush_pending_bytes(pending, pending_bytes, sink)?;
    if !pending.is_empty() {
        let len = data.len();
        pending.push_back(data);
        *pending_bytes = pending_bytes.saturating_add(len);
        if sink_is_stalled(sink, *pending_bytes) {
            sink.send_error("Client read timeout".to_string());
            return Err(SinkAbort::Stalled);
        }
        return Ok(());
    }
    let len = data.len();
    match sink.try_send_bytes(data.clone()) {
        StreamSendStatus::Sent => {
            if sink_is_stalled(sink, *pending_bytes) {
                sink.send_error("Client read timeout".to_string());
                return Err(SinkAbort::Stalled);
            }
            Ok(())
        }
        StreamSendStatus::Full => {
            pending.push_back(data);
            *pending_bytes = pending_bytes.saturating_add(len);
            if sink_is_stalled(sink, *pending_bytes) {
                sink.send_error("Client read timeout".to_string());
                return Err(SinkAbort::Stalled);
            }
            Ok(())
        }
        StreamSendStatus::Closed => Err(SinkAbort::Closed),
    }
}

/// Per-chunk streaming DSP pipeline matching `engine.rs:5826-5893` sample for sample.
struct ChunkDspPipeline {
    lead_gate: Option<LeadGate>,
    varispeeder: VarispeedStream,
    stretcher: WsolaStream,
    shaper: AcousticShaper,
    first_in_chunk: bool,
    prev_post_gap_secs: f64,
}

fn emit_samples(
    samples: &[f32],
    pending: &mut VecDeque<Vec<u8>>,
    pending_bytes: &mut usize,
    sink: &mut dyn StreamChunkSink,
) -> Result<(), SinkAbort> {
    if samples.is_empty() {
        return Ok(());
    }
    if pending.is_empty() {
        if let Some(status) = sink.try_send_f32(samples) {
            match status {
                StreamSendStatus::Sent => return Ok(()),
                StreamSendStatus::Closed => return Err(SinkAbort::Closed),
                StreamSendStatus::Full => {}
            }
        }
    }
    let pcm = samples_to_pcm16_bytes(samples);
    emit_bytes(pcm, pending, pending_bytes, sink)
}

impl ChunkDspPipeline {
    fn new(spec: &StreamChunkSpec, sr: u32) -> Self {
        Self {
            lead_gate: spec.moved_emb.then(|| LeadGate::new(sr)),
            varispeeder: VarispeedStream::new(spec.varispeed),
            stretcher: WsolaStream::new(sr, spec.chunk_speed),
            shaper: AcousticShaper::new(sr, spec.acoustic),
            first_in_chunk: true,
            prev_post_gap_secs: spec.prev_post_gap_secs,
        }
    }

    fn emit_sub(
        &mut self,
        mut sub: Vec<f32>,
        is_end: bool,
        sr: u32,
        last_out: &mut Option<Vec<f32>>,
        pending: &mut VecDeque<Vec<u8>>,
        pending_bytes: &mut usize,
        sink: &mut dyn StreamChunkSink,
    ) -> Result<(), SinkAbort> {
        if !sub.is_empty() {
            if self.first_in_chunk {
                micro_fade_in(&mut sub, sr);
            }
            self.shaper.process_in_place(&mut sub);
        }
        if is_end {
            let tail = self.shaper.flush_tail(sr);
            if !tail.is_empty() {
                sub.extend_from_slice(&tail);
            }
        }
        if sub.is_empty() {
            return Ok(());
        }
        if self.first_in_chunk {
            if let Some(prev) = last_out.as_deref() {
                let pad = pause_pad_samples(prev, &sub, sr, self.prev_post_gap_secs);
                if pad > 0 {
                    let silence = vec![0.0f32; pad];
                    emit_samples(&silence, pending, pending_bytes, sink)?;
                }
            }
            self.first_in_chunk = false;
        }
        emit_samples(&sub, pending, pending_bytes, sink)?;
        *last_out = Some(sub);
        Ok(())
    }

    fn push_raw(
        &mut self,
        raw_48k: &[f32],
        sr: u32,
        last_out: &mut Option<Vec<f32>>,
        pending: &mut VecDeque<Vec<u8>>,
        pending_bytes: &mut usize,
        sink: &mut dyn StreamChunkSink,
    ) -> Result<(), SinkAbort> {
        if raw_48k.is_empty() {
            return Ok(());
        }
        let gated = match self.lead_gate.as_mut() {
            Some(gate) => gate.push(raw_48k),
            None => raw_48k.to_vec(),
        };
        if gated.is_empty() {
            return Ok(());
        }
        let v_var = self.varispeeder.push(&gated);
        let sub = self.stretcher.push(&v_var);
        self.emit_sub(sub, false, sr, last_out, pending, pending_bytes, sink)
    }

    fn finish(
        &mut self,
        sr: u32,
        last_out: &mut Option<Vec<f32>>,
        pending: &mut VecDeque<Vec<u8>>,
        pending_bytes: &mut usize,
        sink: &mut dyn StreamChunkSink,
    ) -> Result<(), SinkAbort> {
        let held = self.lead_gate.as_mut().map(LeadGate::finish).unwrap_or_default();
        let mut out = if held.is_empty() {
            Vec::new()
        } else {
            let v_var = self.varispeeder.push(&held);
            self.stretcher.push(&v_var)
        };
        let v_var = self.varispeeder.finish();
        if !v_var.is_empty() {
            out.extend_from_slice(&self.stretcher.push(&v_var));
        }
        out.extend_from_slice(&self.stretcher.finish());
        self.emit_sub(out, true, sr, last_out, pending, pending_bytes, sink)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotPhase {
    NeedsPrefill,
    Generating,
    Draining,
}

struct StreamClientState {
    chunks: Vec<StreamChunkSpec>,
    chunk_idx: usize,
    sample_rate: u32,
    wav_header: bool,
    wav_header_sent: bool,
    rng: StdRng,
    chunk_rng: StdRng,
    sink: Box<dyn StreamChunkSink>,
    dsp: ChunkDspPipeline,
    last_out: Option<Vec<f32>>,
    pending_pcm: VecDeque<Vec<u8>>,
    pending_bytes: usize,
    code_buf: Vec<Vec<i64>>,
    frames_generated: usize,
    first_audio_emitted: bool,
    chunk_finished: bool,
    phase: SlotPhase,
}

impl StreamClientState {
    fn from_request(req: StreamJobRequest) -> Self {
        let sr = req.sample_rate;
        let rng = match req.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };
        let dsp = ChunkDspPipeline::new(&req.chunks[0], sr);
        Self {
            chunks: req.chunks,
            chunk_idx: 0,
            sample_rate: sr,
            wav_header: req.wav_header,
            wav_header_sent: false,
            chunk_rng: StdRng::seed_from_u64(0),
            rng,
            sink: req.sink,
            dsp,
            last_out: None,
            pending_pcm: VecDeque::new(),
            pending_bytes: 0,
            code_buf: Vec::new(),
            frames_generated: 0,
            first_audio_emitted: false,
            chunk_finished: false,
            phase: SlotPhase::NeedsPrefill,
        }
    }

    fn current_buffered_bytes(&self) -> usize {
        self.sink.buffered_bytes().saturating_add(self.pending_bytes)
    }

    fn is_stalled(&self) -> bool {
        sink_is_stalled(self.sink.as_ref(), self.pending_bytes)
    }
}

fn map_candle<T>(r: candle_core::Result<T>, ctx: &str) -> Result<T, String> {
    r.map_err(|e| format!("{ctx}: {e}"))
}

fn write_slot_dead_guard(state: &FusedFrameState, slot: usize) -> Result<(), String> {
    let dev = state.attn_bias.device();
    let dtype = state.attn_bias.dtype();
    let k_max = state.k_max;
    let mut bias = vec![f32::NEG_INFINITY; k_max];
    if k_max > 0 {
        bias[0] = 0.0;
    }
    let bias_t = map_candle(
        Tensor::from_vec(bias, (1, 1, 1, k_max), dev)
            .and_then(|t| if dtype != DType::F32 { t.to_dtype(dtype) } else { Ok(t) })
            .and_then(|t| t.contiguous()),
        "stream write_slot_dead_guard bias",
    )?;
    map_candle(
        state.attn_bias.slice_set(&bias_t, 0, slot),
        "stream write_slot_dead_guard attn_bias",
    )?;
    let done_t = map_candle(
        Tensor::from_vec(vec![1u8], 1, dev),
        "stream write_slot_dead_guard done_t",
    )?;
    map_candle(
        state.done_b.slice_set(&done_t, 0, slot),
        "stream write_slot_dead_guard done_b",
    )?;
    Ok(())
}

/// Continuous multi-stream scheduler sharing one persistent `FusedFrameState` (`B = max_streams`)
/// and one preallocated right-aligned `MossBatchedStreamPool`.
pub struct TurboStreamScheduler {
    max_streams: usize,
    moss_pool: MossBatchedStreamPool,
    slots: Vec<Option<StreamClientState>>,
    slot_dirty: Vec<bool>,
    pending_new: VecDeque<StreamClientState>,
    paused_continuations: VecDeque<StreamClientState>,
    tick_counter: u64,
    leadin_frames: usize,
    sample_rate: u32,
}

impl TurboStreamScheduler {
    pub fn new(
        codec: &MossAudioCodec,
        max_streams: usize,
        sample_rate: u32,
        leadin_frames: usize,
    ) -> Result<Self, String> {
        let max_streams = max_streams.max(1);
        let moss_pool = MossBatchedStreamPool::new(codec, max_streams)?;
        let mut slots = Vec::with_capacity(max_streams);
        for _ in 0..max_streams {
            slots.push(None);
        }
        Ok(Self {
            max_streams,
            moss_pool,
            slots,
            slot_dirty: vec![true; max_streams],
            pending_new: VecDeque::new(),
            paused_continuations: VecDeque::new(),
            tick_counter: 0,
            leadin_frames: leadin_frames.max(1),
            sample_rate,
        })
    }

    pub fn enqueue(&mut self, req: StreamJobRequest) {
        if req.chunks.is_empty() || req.sink.is_closed() {
            return;
        }
        self.pending_new.push_back(StreamClientState::from_request(req));
    }

    pub fn has_work(&self) -> bool {
        self.slots.iter().any(Option::is_some)
            || !self.pending_new.is_empty()
            || !self.paused_continuations.is_empty()
    }

    pub fn is_completely_idle(&self) -> bool {
        !self.has_work()
    }

    pub fn active_stream_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn pending_count(&self) -> usize {
        self.pending_new.len() + self.paused_continuations.len()
    }

    #[cfg(test)]
    pub(crate) fn paused_count(&self) -> usize {
        self.paused_continuations.len()
    }

    pub fn cancel_all(&mut self, reason: &str) {
        for slot in 0..self.max_streams {
            if let Some(mut st) = self.slots[slot].take() {
                if !st.sink.is_closed() {
                    st.sink.send_error(reason.to_string());
                }
                self.moss_pool.reset_slot(slot);
                self.slot_dirty[slot] = true;
            }
        }
        while let Some(mut st) = self.paused_continuations.pop_front() {
            if !st.sink.is_closed() {
                st.sink.send_error(reason.to_string());
            }
        }
        while let Some(mut st) = self.pending_new.pop_front() {
            if !st.sink.is_closed() {
                st.sink.send_error(reason.to_string());
            }
        }
    }

    fn has_generating_slot(&self) -> bool {
        self.slots
            .iter()
            .any(|s| matches!(s, Some(st) if st.phase == SlotPhase::Generating))
    }

    fn release_slot(&mut self, slot: usize) {
        self.slots[slot] = None;
        self.moss_pool.reset_slot(slot);
        self.slot_dirty[slot] = true;
    }

    /// Runs one scheduler tick: disconnect/stall sweep, admission + left-padded batched prefill,
    /// one fused semantic+acoustic frame step, and dynamic-active batched MOSS decode + DSP.
    pub fn tick(
        &mut self,
        model: &CandleV3Turbo,
        runner: &mut BatchedTurboRunner,
        codec: &MossAudioCodec,
        audio_pad_id: i64,
    ) -> Result<bool, String> {
        if !self.has_work() {
            return Ok(false);
        }

        runner.ensure_stream_state(model, self.max_streams)?;
        let dev = model.device();
        let dtype = model.dtype();
        let b_bucket = self.max_streams;
        {
            let stream_state = runner.stream_state.as_mut().unwrap();
            stream_state.ensure_bucket_constants(b_bucket, &runner.sampler_consts, dev, dtype)?;
        }

        // Capture CUDA Graph on dummy state strictly before any live slot is generating.
        if runner.stream_graph.is_active() && !self.has_generating_slot() {
            let stream_state = runner.stream_state.as_ref().unwrap();
            let heads = &runner.heads;
            let sampler_consts = &runner.sampler_consts;
            runner.stream_graph.ensure_captured(dev, b_bucket, || {
                stream_state.step_once_bucket(model, heads, sampler_consts, b_bucket, false)
            });
        }

        // ── Step 1: Disconnect, Stall, Drain & Backpressure Sweep ────────────
        let mut had_work = false;
        for slot in 0..self.max_streams {
            let mut drop_slot = false;
            if let Some(st) = self.slots[slot].as_mut() {
                had_work = true;
                if st.sink.is_closed() {
                    drop_slot = true;
                } else if flush_pending_bytes(
                    &mut st.pending_pcm,
                    &mut st.pending_bytes,
                    st.sink.as_mut(),
                )
                .is_err()
                {
                    drop_slot = true;
                } else if st.phase == SlotPhase::Draining && st.pending_pcm.is_empty() {
                    drop_slot = true;
                }
            }
            if drop_slot {
                self.release_slot(slot);
            }
        }

        // Sweep paused continuations; unpause drained ones (<= LWM) ahead of pending_new.
        let paused_len = self.paused_continuations.len();
        for _ in 0..paused_len {
            let Some(mut st) = self.paused_continuations.pop_front() else {
                break;
            };
            had_work = true;
            if st.sink.is_closed() {
                continue;
            }
            if flush_pending_bytes(&mut st.pending_pcm, &mut st.pending_bytes, st.sink.as_mut())
                .is_err()
            {
                continue;
            }
            if st.current_buffered_bytes() <= STREAM_LWM_BYTES {
                if let Some(free_slot) = self.slots.iter().position(Option::is_none) {
                    st.phase = SlotPhase::NeedsPrefill;
                    self.slots[free_slot] = Some(st);
                    self.moss_pool.reset_slot(free_slot);
                    self.slot_dirty[free_slot] = true;
                    continue;
                }
            }
            self.paused_continuations.push_back(st);
        }

        // Drop closed pending_new jobs and assign free slots (respecting STREAM_MAX_ADMIT_PER_TICK).
        let mut cur_needs_prefill = self
            .slots
            .iter()
            .filter(|s| matches!(s, Some(st) if st.phase == SlotPhase::NeedsPrefill))
            .count();
        while cur_needs_prefill < STREAM_MAX_ADMIT_PER_TICK {
            let Some(free_slot) = self.slots.iter().position(Option::is_none) else {
                break;
            };
            let Some(mut st) = self.pending_new.pop_front() else {
                break;
            };
            had_work = true;
            if st.sink.is_closed() {
                continue;
            }
            if st.is_stalled() {
                st.sink.send_error("Client read timeout".to_string());
                continue;
            }
            st.phase = SlotPhase::NeedsPrefill;
            self.slots[free_slot] = Some(st);
            self.moss_pool.reset_slot(free_slot);
            self.slot_dirty[free_slot] = true;
            cur_needs_prefill += 1;
        }

        // ── Step 2: Batch-Prefill Admitted / Continuation Slots ──────────────
        let max_ctx = runner
            .stream_state
            .as_ref()
            .unwrap()
            .k_max
            .min(model.cfg().max_pos);
        let mut admit_slots: Vec<usize> = Vec::new();
        for slot in 0..self.max_streams {
            if admit_slots.len() >= STREAM_MAX_ADMIT_PER_TICK {
                break;
            }
            let mut drop_slot = false;
            let mut ready = false;
            if let Some(st) = self.slots[slot].as_mut() {
                if st.phase == SlotPhase::NeedsPrefill {
                    had_work = true;

                    let mut header_ok = true;
                    if st.wav_header && !st.wav_header_sent {
                        let hdr = streaming_wav_header(st.sample_rate).to_vec();
                        match st.sink.try_send_bytes(hdr) {
                            StreamSendStatus::Sent => {
                                st.wav_header_sent = true;
                            }
                            StreamSendStatus::Full => {
                                header_ok = false;
                                if st.is_stalled() {
                                    st.sink.send_error("Client read timeout".to_string());
                                    drop_slot = true;
                                }
                            }
                            StreamSendStatus::Closed => {
                                header_ok = false;
                                drop_slot = true;
                            }
                        }
                    }

                    if header_ok && !drop_slot {
                        let chunk = &st.chunks[st.chunk_idx];
                        if chunk.rows.is_empty() {
                            st.sink.send_error("Prompt stream rỗng.".to_string());
                            drop_slot = true;
                        } else if chunk.rows.len().saturating_add(2) >= max_ctx {
                            st.sink.send_error(format!(
                                "Prompt vượt giới hạn ngữ cảnh ({} >= {max_ctx}).",
                                chunk.rows.len().saturating_add(2)
                            ));
                            drop_slot = true;
                        } else {
                            ready = true;
                        }
                    }
                }
            }
            if drop_slot {
                self.release_slot(slot);
            } else if ready {
                admit_slots.push(slot);
            }
        }

        if !admit_slots.is_empty() {
            let mut anc_list = Vec::with_capacity(admit_slots.len());
            let mut row_refs = Vec::with_capacity(admit_slots.len());
            let mut style_ws = Vec::with_capacity(admit_slots.len());
            for &slot in &admit_slots {
                let st = self.slots[slot].as_ref().unwrap();
                let chunk = &st.chunks[st.chunk_idx];
                anc_list.push(
                    runner
                        .heads
                        .project_speaker_anchor(chunk.anchor_f32.as_deref())?,
                );
                row_refs.push(chunk.rows.as_slice());
                style_ws.push(chunk.style_weights);
            }
            let anchors_u1h = map_candle(
                Tensor::cat(&anc_list, 0).and_then(|t| t.contiguous()),
                "stream prefill anchors_u1h",
            )?;
            let built = runner.heads.build_left_padded_prompts(
                &row_refs,
                &anchors_u1h,
                &style_ws,
                audio_pad_id,
                model.cfg().max_pos,
            )?;
            let (h_last_u, kv_u) = model.semantic_prefill_batched(
                &built.embeds,
                &built.pos_u32,
                &built.attn_bias_5d,
            )?;

            let stream_state = runner.stream_state.as_ref().unwrap();
            let k_max = stream_state.k_max;
            let max_pos = model.cfg().max_pos;
            let n_vq = stream_state.n_vq;

            for (m, &slot) in admit_slots.iter().enumerate() {
                let t_i = built.lens[m];
                let pad_m = built.pads[m];
                let st = self.slots[slot].as_mut().unwrap();
                let chunk = &st.chunks[st.chunk_idx];

                let cap = chunk
                    .max_frames
                    .min(max_pos.saturating_sub(t_i.saturating_add(2)))
                    .max(1);
                let min_frames = chunk.min_frames.min(cap);
                let sp = BatchedRowSampling {
                    temperature: chunk.temperature,
                    top_k: chunk.top_k,
                    top_p: chunk.top_p,
                    repetition_penalty: chunk.repetition_penalty,
                    repetition_window: chunk.repetition_window,
                    min_frames,
                    max_frames: cap,
                };
                st.chunk_rng = StdRng::seed_from_u64(st.rng.r#gen::<u64>());

                // Write each newcomer's unpadded KV slice contiguously into its persistent row at col 0..t_i.
                for (l, (pre_k, pre_v)) in kv_u.iter().enumerate() {
                    let k_m = map_candle(
                        pre_k
                            .narrow(0, m, 1)
                            .and_then(|t| t.narrow(2, pad_m, t_i))
                            .and_then(|t| t.contiguous()),
                        "stream prefill k_m",
                    )?;
                    let v_m = map_candle(
                        pre_v
                            .narrow(0, m, 1)
                            .and_then(|t| t.narrow(2, pad_m, t_i))
                            .and_then(|t| t.contiguous()),
                        "stream prefill v_m",
                    )?;
                    map_candle(
                        stream_state.k_cache[l]
                            .narrow(0, slot, 1)
                            .and_then(|t| t.slice_set(&k_m, 2, 0)),
                        "stream prefill write k_cache",
                    )?;
                    map_candle(
                        stream_state.v_cache[l]
                            .narrow(0, slot, 1)
                            .and_then(|t| t.slice_set(&v_m, 2, 0)),
                        "stream prefill write v_cache",
                    )?;
                }

                let h_m = map_candle(
                    h_last_u.narrow(0, m, 1).and_then(|t| t.contiguous()),
                    "stream prefill h_m",
                )?;
                map_candle(
                    stream_state.last_hidden.slice_set(&h_m, 0, slot),
                    "stream prefill write last_hidden",
                )?;
                let anc_m = map_candle(
                    anchors_u1h.narrow(0, m, 1).and_then(|t| t.contiguous()),
                    "stream prefill anc_m",
                )?;
                map_candle(
                    stream_state.anchor.slice_set(&anc_m, 0, slot),
                    "stream prefill write anchor",
                )?;

                let pos_clamped = t_i.min(k_max.saturating_sub(1)) as u32;
                let rope_clamped = t_i.min(max_pos.saturating_sub(1)) as u32;
                map_candle(
                    Tensor::from_vec(vec![pos_clamped], (1, 1), dev)
                        .and_then(|t| stream_state.write_pos.slice_set(&t, 0, slot)),
                    "stream prefill write_pos",
                )?;
                map_candle(
                    Tensor::from_vec(vec![rope_clamped], (1, 1), dev)
                        .and_then(|t| stream_state.rope_pos.slice_set(&t, 0, slot)),
                    "stream prefill rope_pos",
                )?;

                let mut bias_row = vec![f32::NEG_INFINITY; k_max];
                for col in 0..t_i.min(k_max) {
                    bias_row[col] = 0.0;
                }
                let bias_t = map_candle(
                    Tensor::from_vec(bias_row, (1, 1, 1, k_max), dev)
                        .and_then(|t| if dtype != DType::F32 { t.to_dtype(dtype) } else { Ok(t) })
                        .and_then(|t| t.contiguous()),
                    "stream prefill bias_t",
                )?;
                map_candle(
                    stream_state.attn_bias.slice_set(&bias_t, 0, slot),
                    "stream prefill write attn_bias",
                )?;

                let (_, _, _, r0) = sp.compute_channel_params(0);
                stream_state.rep_hist.reset_rows(
                    slot,
                    1,
                    &[sp.repetition_window as u32],
                    &[r0],
                )?;
                for ch in 0..n_vq {
                    let (tc, kc, pc, _) = sp.compute_channel_params(ch);
                    map_candle(
                        Tensor::from_vec(vec![tc], (1, 1), dev)
                            .and_then(|t| stream_state.temps[ch].slice_set(&t, 0, slot)),
                        "stream prefill write temp",
                    )?;
                    map_candle(
                        Tensor::from_vec(vec![kc as u32], (1, 1), dev)
                            .and_then(|t| stream_state.top_ks[ch].slice_set(&t, 0, slot)),
                        "stream prefill write top_k",
                    )?;
                    map_candle(
                        Tensor::from_vec(vec![pc], (1, 1), dev)
                            .and_then(|t| stream_state.top_ps[ch].slice_set(&t, 0, slot)),
                        "stream prefill write top_p",
                    )?;
                }

                BatchedTurboRunner::fill_rand_ring_row(stream_state, slot, &mut st.chunk_rng)?;

                map_candle(
                    Tensor::from_vec(vec![min_frames as u32], 1, dev)
                        .and_then(|t| stream_state.min_frames_b.slice_set(&t, 0, slot)),
                    "stream prefill min_frames_b",
                )?;
                map_candle(
                    Tensor::from_vec(vec![cap as u32], 1, dev)
                        .and_then(|t| stream_state.max_frames_b.slice_set(&t, 0, slot)),
                    "stream prefill max_frames_b",
                )?;
                map_candle(
                    Tensor::from_vec(vec![0u8], 1, dev)
                        .and_then(|t| stream_state.done_b.slice_set(&t, 0, slot)),
                    "stream prefill done_b",
                )?;
                map_candle(
                    Tensor::from_vec(vec![0u32], 1, dev)
                        .and_then(|t| stream_state.valid_len_b.slice_set(&t, 0, slot)),
                    "stream prefill valid_len_b",
                )?;
                map_candle(
                    Tensor::from_vec(vec![0u32], (1, 1), dev)
                        .and_then(|t| stream_state.frame_idx_b.slice_set(&t, 0, slot)),
                    "stream prefill frame_idx_b",
                )?;

                self.moss_pool.reset_slot(slot);
                self.slot_dirty[slot] = false;
                st.code_buf.clear();
                st.frames_generated = 0;
                st.first_audio_emitted = false;
                st.chunk_finished = false;
                st.phase = SlotPhase::Generating;
            }
        }

        // Dead-slot NaN guard for any inactive/empty slot that has not been marked yet.
        {
            let stream_state = runner.stream_state.as_ref().unwrap();
            for slot in 0..self.max_streams {
                let is_generating =
                    matches!(self.slots[slot], Some(ref st) if st.phase == SlotPhase::Generating);
                if !is_generating && self.slot_dirty[slot] {
                    write_slot_dead_guard(stream_state, slot)?;
                    self.slot_dirty[slot] = false;
                }
            }
        }

        if !self.has_generating_slot() {
            return Ok(had_work);
        }

        // ── Step 3: Step 1 Frame Across `stream_state` ───────────────────────
        let n_vq = {
            let stream_state = runner.stream_state.as_ref().unwrap();
            for slot in 0..self.max_streams {
                if let Some(st) = self.slots[slot].as_mut() {
                    if st.phase == SlotPhase::Generating
                        && !st.chunk_finished
                        && st.frames_generated > 0
                        && st.frames_generated % GPU_RAND_RING_LEN == 0
                    {
                        BatchedTurboRunner::fill_rand_ring_row(
                            stream_state,
                            slot,
                            &mut st.chunk_rng,
                        )?;
                    }
                }
            }
            stream_state.n_vq
        };

        let (flat_codes, done_vec) = {
            let stream_state = runner.stream_state.as_ref().unwrap();
            let heads = &runner.heads;
            let sampler_consts = &runner.sampler_consts;
            map_candle(
                runner.stream_graph.step(b_bucket, || {
                    stream_state.step_once_bucket(model, heads, sampler_consts, b_bucket, false)
                }),
                "stream scheduler step_once_bucket",
            )?;
            let flat_codes = map_candle(
                stream_state
                    .latest_codes
                    .narrow(0, 0, b_bucket)
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.to_vec1::<u32>()),
                "stream scheduler read latest_codes",
            )?;
            let done_vec = map_candle(
                stream_state
                    .done_b
                    .narrow(0, 0, b_bucket)
                    .and_then(|t| t.to_vec1::<u8>()),
                "stream scheduler read done_b",
            )?;
            (flat_codes, done_vec)
        };

        self.tick_counter = self.tick_counter.wrapping_add(1);

        for slot in 0..self.max_streams {
            if let Some(st) = self.slots[slot].as_mut() {
                if st.phase == SlotPhase::Generating && !st.chunk_finished {
                    let base = slot * n_vq;
                    let frame: Vec<i64> = flat_codes[base..base + n_vq]
                        .iter()
                        .map(|&c| c as i64)
                        .collect();
                    st.code_buf.push(frame);
                    st.frames_generated += 1;
                    if done_vec[slot] != 0 {
                        st.chunk_finished = true;
                    }
                }
            }
        }

        // ── Step 4: Dynamic-Active Batched MOSS `decode_step_batch` + DSP ───
        let on_hop = self.tick_counter % (STREAM_CODEC_HOP_FRAMES as u64) == 0;
        let mut active_slots: Vec<usize> = Vec::new();
        for slot in 0..self.max_streams {
            let Some(st) = self.slots[slot].as_ref() else {
                continue;
            };
            if st.phase != SlotPhase::Generating || st.code_buf.is_empty() {
                continue;
            }
            let leadin_ready = !st.first_audio_emitted && st.code_buf.len() >= self.leadin_frames;
            if on_hop || leadin_ready || st.chunk_finished {
                active_slots.push(slot);
            }
        }

        if !active_slots.is_empty() {
            let batch_refs: Vec<&[Vec<i64>]> = active_slots
                .iter()
                .map(|&s| self.slots[s].as_ref().unwrap().code_buf.as_slice())
                .collect();
            let wavs = codec.decode_step_batch(&mut self.moss_pool, &active_slots, &batch_refs)?;
            let sr = self.sample_rate;
            for (slot, wav) in active_slots.into_iter().zip(wavs.into_iter()) {
                let mut drop_slot = false;
                if let Some(st) = self.slots[slot].as_mut() {
                    st.code_buf.clear();
                    st.first_audio_emitted = true;
                    if st
                        .dsp
                        .push_raw(
                            &wav,
                            sr,
                            &mut st.last_out,
                            &mut st.pending_pcm,
                            &mut st.pending_bytes,
                            st.sink.as_mut(),
                        )
                        .is_err()
                    {
                        drop_slot = true;
                    }
                }
                if drop_slot {
                    self.release_slot(slot);
                }
            }
        }

        // Flush completed chunks and advance/park/complete streams cleanly.
        let sr = self.sample_rate;
        for slot in 0..self.max_streams {
            let finished = matches!(
                self.slots[slot],
                Some(ref st) if st.phase == SlotPhase::Generating && st.chunk_finished
            );
            if !finished {
                continue;
            }
            let mut st = self.slots[slot].take().unwrap();
            if st
                .dsp
                .finish(
                    sr,
                    &mut st.last_out,
                    &mut st.pending_pcm,
                    &mut st.pending_bytes,
                    st.sink.as_mut(),
                )
                .is_err()
            {
                self.moss_pool.reset_slot(slot);
                self.slot_dirty[slot] = true;
                continue;
            }
            self.moss_pool.reset_slot(slot);
            self.slot_dirty[slot] = true;

            if st.chunk_idx + 1 < st.chunks.len() {
                st.chunk_idx += 1;
                st.dsp = ChunkDspPipeline::new(&st.chunks[st.chunk_idx], st.sample_rate);
                st.code_buf.clear();
                st.frames_generated = 0;
                st.first_audio_emitted = false;
                st.chunk_finished = false;
                if st.current_buffered_bytes() >= STREAM_HWM_BYTES {
                    self.paused_continuations.push_back(st);
                } else {
                    st.phase = SlotPhase::NeedsPrefill;
                    self.slots[slot] = Some(st);
                }
            } else if !st.pending_pcm.is_empty() {
                st.phase = SlotPhase::Draining;
                self.slots[slot] = Some(st);
            }
            // Otherwise all chunks done and flushed: dropping `st` closes `sink` cleanly (EOF).
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batched_turbo::DeviceTurboHeads;
    use crate::candle_v3_turbo::CandleTurboConfig;
    use candle_core::Device;
    use std::path::PathBuf;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestSink {
        bytes: Arc<std::sync::Mutex<Vec<u8>>>,
        closed: Arc<AtomicBool>,
        buffered: Arc<AtomicUsize>,
        drain_age_ms: Arc<AtomicUsize>,
        errors: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl TestSink {
        fn new() -> (
            Self,
            Arc<std::sync::Mutex<Vec<u8>>>,
            Arc<AtomicBool>,
            Arc<AtomicUsize>,
            Arc<AtomicUsize>,
            Arc<std::sync::Mutex<Vec<String>>>,
        ) {
            let bytes = Arc::new(std::sync::Mutex::new(Vec::new()));
            let closed = Arc::new(AtomicBool::new(false));
            let buffered = Arc::new(AtomicUsize::new(0));
            let drain_age_ms = Arc::new(AtomicUsize::new(0));
            let errors = Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    bytes: bytes.clone(),
                    closed: closed.clone(),
                    buffered: buffered.clone(),
                    drain_age_ms: drain_age_ms.clone(),
                    errors: errors.clone(),
                },
                bytes,
                closed,
                buffered,
                drain_age_ms,
                errors,
            )
        }
    }

    impl StreamChunkSink for TestSink {
        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::Relaxed)
        }

        fn buffered_bytes(&self) -> usize {
            self.buffered.load(Ordering::Relaxed)
        }

        fn last_drain_age_ms(&self) -> u64 {
            self.drain_age_ms.load(Ordering::Relaxed) as u64
        }

        fn try_send_bytes(&mut self, data: Vec<u8>) -> StreamSendStatus {
            if self.is_closed() {
                return StreamSendStatus::Closed;
            }
            self.bytes.lock().unwrap().extend_from_slice(&data);
            StreamSendStatus::Sent
        }

        fn send_error(&mut self, err: String) {
            self.errors.lock().unwrap().push(err);
        }
    }

    fn write_mini_safetensors(path: &PathBuf, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut raw_bytes = Vec::new();
        for (name, shape, data) in tensors {
            let start = raw_bytes.len();
            for &v in data {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let end = raw_bytes.len();
            let shape_json = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_json}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let mut header = format!("{{{}}}", header_entries.join(","));
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut out = Vec::with_capacity(8 + header.len() + raw_bytes.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&raw_bytes);
        std::fs::write(path, out).expect("write mini safetensors");
    }

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) + seed * 13.7) * 0.371).sin() * scale)
            .collect()
    }

    fn make_mini_moss_codec(tag: &str, num_quantizers: usize, codebook_size: usize) -> (MossAudioCodec, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "vieneu_stream_sched_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp codec dir");

        let config_json = format!(
            r#"{{
  "sampling_rate": 48000,
  "downsample_rate": 8,
  "number_channels": 2,
  "enable_channel_interleave": true,
  "causal_transformer_context_duration": 0.0005,
  "encoder_kwargs": [
    {{ "module_type": "PatchedPretransform", "patch_size": 8 }}
  ],
  "decoder_kwargs": [
    {{ "module_type": "PatchedPretransform", "patch_size": 2 }},
    {{ "module_type": "Transformer", "d_model": 8, "num_heads": 2, "num_layers": 1, "context_duration": 0.0005, "causal": true }},
    {{ "module_type": "PatchedPretransform", "patch_size": 8 }}
  ],
  "quantizer_kwargs": {{
    "input_dim": 16,
    "rvq_dim": 16,
    "output_dim": 16,
    "num_quantizers": {num_quantizers},
    "codebook_size": {codebook_size},
    "codebook_dim": 16
  }}
}}"#
        );
        std::fs::write(dir.join("config.json"), config_json).expect("write moss config.json");

        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut owned_names = Vec::new();
        for q in 0..num_quantizers {
            owned_names.push(format!("quantizer.quantizers.{q}.codebook.weight"));
        }
        for (q, name) in owned_names.iter().enumerate() {
            tensors.push((
                name.as_str(),
                vec![codebook_size, 16],
                det_vec(codebook_size * 16, 10.0 + q as f32, 0.3),
            ));
        }
        tensors.push((
            "decoder.1.transformer.layers.0.norm1.weight",
            vec![8],
            vec![1.0; 8],
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.norm1.bias",
            vec![8],
            vec![0.0; 8],
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.self_attn.in_proj.weight",
            vec![24, 8],
            det_vec(24 * 8, 1.0, 0.2),
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.self_attn.out_proj.weight",
            vec![8, 8],
            det_vec(8 * 8, 2.0, 0.2),
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.layer_scale_1.scale",
            vec![8],
            vec![0.5; 8],
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.norm2.weight",
            vec![8],
            vec![1.0; 8],
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.norm2.bias",
            vec![8],
            vec![0.0; 8],
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.ffn.0.weight",
            vec![16, 8],
            det_vec(16 * 8, 3.0, 0.2),
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.ffn.2.weight",
            vec![8, 16],
            det_vec(8 * 16, 4.0, 0.2),
        ));
        tensors.push((
            "decoder.1.transformer.layers.0.layer_scale_2.scale",
            vec![8],
            vec![0.5; 8],
        ));

        write_mini_safetensors(&dir.join("model.safetensors"), &tensors);
        let codec = MossAudioCodec::load_from_dir(&dir, &Device::Cpu).expect("load mini moss codec");
        (codec, dir)
    }

    fn mini_turbo_cfg() -> CandleTurboConfig {
        CandleTurboConfig {
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rotary_dim: 8,
            max_pos: 64,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            n_vq: 4,
            text_vocab_size: 32,
            audio_vocab_size: 16,
            local_num_hidden_layers: 1,
            local_num_attention_heads: 4,
            local_head_dim: 8,
        }
    }

    fn make_runner(model: &CandleV3Turbo, max_streams: usize) -> BatchedTurboRunner {
        let heads = DeviceTurboHeads::from_host_weights(
            &model.text_emb_f32,
            &model.audio_emb_f32,
            model.text_vocab,
            model.audio_vocab,
            model.cfg.n_vq,
            model.cfg.hidden_size,
            5,
            &[16, 17, 18],
            model.xvec_w.as_deref(),
            model.xvec_b.as_deref(),
            model.xvec_ln_w.as_deref(),
            model.xvec_ln_b.as_deref(),
            1e-5,
            model.spk_dim,
            DType::F32,
            &Device::Cpu,
        )
        .expect("build DeviceTurboHeads");
        BatchedTurboRunner::new_with_eos(model, heads, 4, max_streams, 6, false)
            .expect("build BatchedTurboRunner")
    }

    fn make_chunk_spec(prompt_len: usize, min_frames: usize, max_frames: usize, seed: i64) -> StreamChunkSpec {
        let audio_pad = 16i64;
        let mut rows = Vec::with_capacity(prompt_len);
        for ti in 0..prompt_len {
            let mut row = vec![audio_pad; 5];
            row[0] = if ti == 0 {
                16
            } else {
                3 + ((ti as i64 + seed) % 10)
            };
            rows.push(row);
        }
        StreamChunkSpec {
            rows,
            anchor_f32: Some(vec![0.2, -0.1, 0.3, 0.1, -0.2, 0.4, 0.0, 0.1]),
            style_weights: [1.0, 0.0, 0.0],
            moved_emb: false,
            temperature: 0.7,
            top_k: 12,
            top_p: 0.9,
            repetition_penalty: 1.1,
            repetition_window: 16,
            min_frames,
            max_frames,
            varispeed: 1.0,
            chunk_speed: 1.0,
            acoustic: AcousticProfile::Neutral,
            prev_post_gap_secs: 0.0,
        }
    }

    #[test]
    fn test_stream_scheduler_off_phase_admit_and_disconnect() {
        let cfg = mini_turbo_cfg();
        let model = CandleV3Turbo::new_synthetic_for_test(cfg.clone(), 42).unwrap();
        let (codec, tmp_dir) = make_mini_moss_codec("off_phase", cfg.n_vq, cfg.audio_vocab_size);
        let mut runner = make_runner(&model, 2);
        let mut sched = TurboStreamScheduler::new(&codec, 2, 48_000, 2).unwrap();

        let (sink_a, _bytes_a, closed_a, _buf_a, _age_a, errs_a) = TestSink::new();
        sched.enqueue(StreamJobRequest {
            chunks: vec![make_chunk_spec(6, 5, 8, 1)],
            sample_rate: 48_000,
            wav_header: true,
            seed: Some(101),
            sink: Box::new(sink_a),
        });

        assert!(sched.tick(&model, &mut runner, &codec, 16).unwrap());
        assert_eq!(sched.active_stream_count(), 1);
        assert!(sched.tick(&model, &mut runner, &codec, 16).unwrap());
        assert_eq!(sched.active_stream_count(), 1);

        // Admit Stream B off-phase into slot 1 while Stream A is still alive in slot 0.
        let (sink_b, bytes_b, _closed_b, _buf_b, _age_b, errs_b) = TestSink::new();
        sched.enqueue(StreamJobRequest {
            chunks: vec![make_chunk_spec(9, 4, 6, 2)],
            sample_rate: 48_000,
            wav_header: true,
            seed: Some(202),
            sink: Box::new(sink_b),
        });
        assert!(sched.tick(&model, &mut runner, &codec, 16).unwrap());
        assert_eq!(sched.active_stream_count(), 2);

        // Disconnect Stream A mid-stream; its slot must be freed immediately on the next tick.
        closed_a.store(true, Ordering::Relaxed);
        assert!(sched.tick(&model, &mut runner, &codec, 16).unwrap());
        assert_eq!(sched.active_stream_count(), 1);

        let mut guard = 0usize;
        while sched.has_work() && guard < 32 {
            sched.tick(&model, &mut runner, &codec, 16).unwrap();
            guard += 1;
        }
        assert!(sched.is_completely_idle());
        assert!(errs_a.lock().unwrap().is_empty());
        assert!(errs_b.lock().unwrap().is_empty());

        let out_b = bytes_b.lock().unwrap();
        assert!(out_b.len() > 44, "expected WAV header + PCM16 bytes, got {}", out_b.len());
        assert_eq!(&out_b[0..4], b"RIFF");
        assert_eq!(&out_b[8..12], b"WAVE");
        assert_eq!(&out_b[36..40], b"data");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_stream_scheduler_hwm_park_and_multi_chunk_continuity() {
        let cfg = mini_turbo_cfg();
        let model = CandleV3Turbo::new_synthetic_for_test(cfg.clone(), 99).unwrap();
        let (codec, tmp_dir) = make_mini_moss_codec("hwm_park", cfg.n_vq, cfg.audio_vocab_size);
        let mut runner = make_runner(&model, 2);
        let mut sched = TurboStreamScheduler::new(&codec, 2, 48_000, 2).unwrap();

        // (a) Below HWM: multi-chunk stream retains its slot across chunk 0 -> chunk 1.
        let (sink_fast, bytes_fast, _closed_fast, _buf_fast, _age_fast, errs_fast) = TestSink::new();
        let mut c1 = make_chunk_spec(5, 3, 4, 3);
        c1.prev_post_gap_secs = 0.05;
        sched.enqueue(StreamJobRequest {
            chunks: vec![make_chunk_spec(6, 3, 4, 1), c1],
            sample_rate: 48_000,
            wav_header: false,
            seed: Some(303),
            sink: Box::new(sink_fast),
        });
        let mut saw_chunk_transition = false;
        for _ in 0..32 {
            if !sched.has_work() {
                break;
            }
            sched.tick(&model, &mut runner, &codec, 16).unwrap();
            assert_eq!(sched.paused_count(), 0);
            if let Some(Some(st)) = sched.slots.first() {
                if st.chunk_idx == 1 {
                    saw_chunk_transition = true;
                }
            }
        }
        assert!(sched.is_completely_idle());
        assert!(saw_chunk_transition, "expected slot 0 to transition directly to chunk 1");
        assert!(errs_fast.lock().unwrap().is_empty());
        assert!(!bytes_fast.lock().unwrap().is_empty());

        // (b) At/above HWM: stream parks in paused_continuations, frees slot, and resumes at LWM.
        let (sink_bp, bytes_bp, _closed_bp, buf_bp, _age_bp, errs_bp) = TestSink::new();
        buf_bp.store(STREAM_HWM_BYTES, Ordering::Relaxed);
        let mut c2 = make_chunk_spec(5, 3, 4, 4);
        c2.prev_post_gap_secs = 0.02;
        sched.enqueue(StreamJobRequest {
            chunks: vec![make_chunk_spec(6, 3, 4, 2), c2],
            sample_rate: 48_000,
            wav_header: false,
            seed: Some(404),
            sink: Box::new(sink_bp),
        });

        let mut parked = false;
        for _ in 0..16 {
            sched.tick(&model, &mut runner, &codec, 16).unwrap();
            if sched.paused_count() == 1 {
                parked = true;
                assert_eq!(sched.active_stream_count(), 0);
                break;
            }
        }
        assert!(parked, "expected stream to park in paused_continuations at HWM");

        // While still above LWM, it must stay parked.
        buf_bp.store(STREAM_LWM_BYTES + 1, Ordering::Relaxed);
        sched.tick(&model, &mut runner, &codec, 16).unwrap();
        assert_eq!(sched.paused_count(), 1);
        assert_eq!(sched.active_stream_count(), 0);

        let len_after_chunk0 = bytes_bp.lock().unwrap().len();
        assert!(len_after_chunk0 > 0);

        // Drain to LWM: next tick must resume and complete chunk 1.
        buf_bp.store(STREAM_LWM_BYTES, Ordering::Relaxed);
        for _ in 0..24 {
            if !sched.has_work() {
                break;
            }
            sched.tick(&model, &mut runner, &codec, 16).unwrap();
        }
        assert!(sched.is_completely_idle());
        assert!(errs_bp.lock().unwrap().is_empty());
        assert!(
            bytes_bp.lock().unwrap().len() > len_after_chunk0,
            "expected resumed chunk 1 to emit additional PCM16 bytes"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
