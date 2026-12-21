//! Pure-Rust pitch-preserving speech time-scale modification via Transient-Protected
//! Pitch-Synchronous Overlap-Add (TD-PICOLA / `libsonic`-style glottal-period scaling).
//!
//! Designed specifically for mono 24–48 kHz Vietnamese speech across `0.5×–2.0×`:
//! - **Strictly monotonic forward cursor:** the read pointer NEVER moves backwards,
//!   completely eliminating the zero-lag self-lock & backward rewind stutter of naive WSOLA
//!   at `speed < 1.0` (e.g. `0.75×`, `0.80×`).
//! - **Fundamental pitch period lock + octave-doubling guard:** locks onto the shortest
//!   glottal pitch period `T0` (`66–400 Hz`, ~2.5–15 ms) via Normalized Cross-Correlation,
//!   preserving exact fundamental frequency `F0` and Vietnamese 6-tone contours.
//! - **Transient & unvoiced consonant protection:** plosives (`p, t, c, đ`) and unvoiced
//!   fricatives (`s, x, kh, th`) pass through `1:1` verbatim when slowing down instead of
//!   duplicating noisy bursts; time expansion happens smoothly inside periodic voiced vowels
//!   and breath pauses.
//! - **C1-continuous raised-cosine period interpolation (`A + M + B` for slow, `C` for fast):**
//!   every splice connects consecutive original samples `x[k-1] -> x[k]`, with zero clicks
//!   and bit-exact parity between batch (`time_stretch_wsola`) and streaming (`WsolaStream`).

use std::f64::consts::PI;

/// Returns `true` when `speed` is effectively `1.0` (no time-stretching needed).
#[inline]
pub fn is_unity_speed(speed: f32) -> bool {
    !speed.is_finite() || (speed - 1.0).abs() <= 1e-3
}

#[derive(Debug, Clone, Copy)]
enum FrameAnalysis {
    Silence {
        period: usize,
    },
    Speech {
        period: usize,
        ncc: f64,
        is_transient: bool,
        stable_envelope: bool,
    },
}

/// Streaming transient-protected pitch-synchronous time-stretcher (`speed` in `[0.5, 2.0]`).
pub struct WsolaStream {
    passthrough: bool,
    speed: f64,
    inv_speed: f64,
    p_min: usize,
    p_max: usize,
    corr_len: usize,
    sil_period: usize,
    lookahead: usize,
    max_slow_debt: f64,
    max_fast_transient_credit: f64,
    force_fast_credit: f64,
    buf: Vec<f32>,
    pos: usize,
    need_extra_out: f64,
}

impl WsolaStream {
    pub fn new(sample_rate: u32, speed: f32) -> Self {
        let clamped = if speed.is_finite() {
            speed.clamp(0.5, 2.0)
        } else {
            1.0
        };
        if is_unity_speed(clamped) {
            return Self {
                passthrough: true,
                speed: 1.0,
                inv_speed: 1.0,
                p_min: 0,
                p_max: 0,
                corr_len: 0,
                sil_period: 0,
                lookahead: 0,
                max_slow_debt: 0.0,
                max_fast_transient_credit: 0.0,
                force_fast_credit: 0.0,
                buf: Vec::new(),
                pos: 0,
                need_extra_out: 0.0,
            };
        }

        let sr = sample_rate.max(8_000) as usize;
        // Fundamental pitch range 66.7 Hz .. 400 Hz (2.5 ms .. 15.0 ms).
        let p_min = ((sr * 25) / 10_000).max(16);
        let p_max = ((sr * 150) / 10_000).max(p_min + 16);
        let corr_len = ((sr * 10) / 1000).max(32);
        let sil_period = ((sr * 10) / 1000).max(32);
        let lookahead = (2 * p_max).max(p_max + corr_len);
        let speed_f = clamped as f64;

        Self {
            passthrough: false,
            speed: speed_f,
            inv_speed: 1.0 / speed_f,
            p_min,
            p_max,
            corr_len,
            sil_period,
            lookahead,
            max_slow_debt: 0.050 * (sr as f64),
            max_fast_transient_credit: 0.035 * (sr as f64),
            force_fast_credit: 0.025 * (sr as f64),
            buf: Vec::with_capacity(lookahead * 4),
            pos: 0,
            need_extra_out: 0.0,
        }
    }

    /// Feeds new input samples and returns all newly available time-stretched samples.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        if self.passthrough {
            return samples.to_vec();
        }
        self.buf.extend_from_slice(samples);
        let mut out = Vec::with_capacity(((samples.len() as f64) * self.inv_speed) as usize + 128);
        self.process_ready(&mut out);
        self.compact_buf();
        out
    }

    /// Flushes remaining buffered tail at the end of a sentence/utterance and resets state.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.passthrough {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.process_ready(&mut out);
        if self.pos < self.buf.len() {
            out.extend_from_slice(&self.buf[self.pos..]);
        }
        self.buf.clear();
        self.pos = 0;
        self.need_extra_out = 0.0;
        out
    }

    fn compact_buf(&mut self) {
        if self.pos >= 4096 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn process_ready(&mut self, out: &mut Vec<f32>) {
        while self.pos + self.lookahead <= self.buf.len() {
            if self.speed < 1.0 {
                // Slowing down: only analyze pitch when we have enough accumulated time debt,
                // or quickly step verbatim over unvoiced/transient consonants.
                let min_trigger = 0.5 * (self.p_min as f64);
                if self.need_extra_out < min_trigger {
                    self.emit_verbatim(out, self.p_min);
                    continue;
                }
                match self.analyze_frame(self.pos) {
                    FrameAnalysis::Silence { period } => {
                        if self.need_extra_out >= 0.5 * (period as f64) {
                            self.emit_slow_insert(out, period);
                        } else {
                            self.emit_verbatim(out, self.p_min);
                        }
                    }
                    FrameAnalysis::Speech {
                        period,
                        ncc,
                        is_transient,
                        stable_envelope,
                    } => {
                        let stretchable = !is_transient && ncc >= 0.68 && stable_envelope;
                        if stretchable && self.need_extra_out >= 0.5 * (period as f64) {
                            self.emit_slow_insert(out, period);
                        } else {
                            // Protect consonants & transients: verbatim 1:1 copy, capped debt.
                            self.emit_verbatim(out, self.p_min);
                            if self.need_extra_out > self.max_slow_debt {
                                self.need_extra_out = self.max_slow_debt;
                            }
                        }
                    }
                }
            } else {
                // Speeding up (`speed > 1.0`)
                let min_trigger = -0.5 * (self.p_min as f64);
                if self.need_extra_out > min_trigger {
                    self.emit_verbatim(out, self.p_min);
                    continue;
                }
                match self.analyze_frame(self.pos) {
                    FrameAnalysis::Silence { period } => {
                        if self.need_extra_out <= -0.5 * (period as f64) {
                            self.emit_fast_compress(out, period);
                        } else {
                            self.emit_verbatim(out, self.p_min);
                        }
                    }
                    FrameAnalysis::Speech {
                        period,
                        ncc,
                        is_transient,
                        ..
                    } => {
                        if is_transient && self.need_extra_out > -self.max_fast_transient_credit {
                            self.emit_verbatim(out, self.p_min);
                        } else if (ncc >= 0.55 || self.need_extra_out <= -self.force_fast_credit)
                            && self.need_extra_out <= -0.5 * (period as f64)
                        {
                            self.emit_fast_compress(out, period);
                        } else {
                            self.emit_verbatim(out, self.p_min);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn emit_verbatim(&mut self, out: &mut Vec<f32>, step: usize) {
        let end = self.pos + step;
        out.extend_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        self.need_extra_out += (step as f64) * (self.inv_speed - 1.0);
    }

    /// Pitch-synchronous expansion (`speed < 1.0`):
    /// - Moderate slowdown (`>= 0.66×` or moderate debt): `A + M + B` (`2P -> 3P`, `pos += 2P`),
    ///   guaranteeing `B` is emitted verbatim and no period is synthesized twice in a row.
    /// - Extreme slowdown (`< 0.66×` with large debt, e.g. `0.50×`): `A + M` (`1P -> 2P`, `pos += P`).
    /// Both variants are C1-continuous at every splice (`x[k-1] -> x[k]`).
    fn emit_slow_insert(&mut self, out: &mut Vec<f32>, p: usize) {
        let a_start = self.pos;
        let b_start = self.pos + p;
        let b_end = b_start + p;
        let p_f = p as f64;
        let extreme = self.speed < 0.66 && self.need_extra_out >= 1.35 * p_f;

        out.extend_from_slice(&self.buf[a_start..b_start]); // A
        let inv_p = PI / p_f;
        for k in 0..p {
            let w = (0.5 - 0.5 * (((k as f64) + 0.5) * inv_p).cos()) as f32;
            let a = self.buf[a_start + k];
            let b = self.buf[b_start + k];
            out.push((1.0 - w) * b + w * a); // M: B[0] -> A[P-1]
        }
        if extreme {
            self.pos = b_start;
            self.need_extra_out += p_f * self.inv_speed - 2.0 * p_f;
        } else {
            out.extend_from_slice(&self.buf[b_start..b_end]); // B
            self.pos = b_end;
            self.need_extra_out += (2.0 * p_f) * self.inv_speed - 3.0 * p_f;
        }
    }

    /// Pitch-synchronous compression (`speed > 1.0`):
    /// Blends `A` (`[pos..pos+P]`) and `B` (`[pos+P..pos+2P]`) into `C` (`1P` samples),
    /// advancing `pos += 2P`. C1-continuous at both ends (`A[0]` and `B[P-1]`).
    fn emit_fast_compress(&mut self, out: &mut Vec<f32>, p: usize) {
        let a_start = self.pos;
        let b_start = self.pos + p;
        let p_f = p as f64;
        let inv_p = PI / p_f;
        for k in 0..p {
            let w = (0.5 - 0.5 * (((k as f64) + 0.5) * inv_p).cos()) as f32;
            let a = self.buf[a_start + k];
            let b = self.buf[b_start + k];
            out.push((1.0 - w) * a + w * b); // C: A[0] -> B[P-1]
        }
        self.pos = b_start + p;
        self.need_extra_out += (2.0 * p_f) * self.inv_speed - p_f;
    }

    fn analyze_frame(&self, pos: usize) -> FrameAnalysis {
        let len = self.corr_len;
        let ref_slice = &self.buf[pos..pos + len];
        let e_ref: f64 = ref_slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let rms = (e_ref / (len as f64)).sqrt();
        if rms < 0.005 {
            return FrameAnalysis::Silence {
                period: self.sil_period,
            };
        }

        // Detect sharp plosive/onset/offset transients across two adjacent ~5 ms sub-windows.
        let sub = (self.p_min * 2).min(len / 2);
        let e0: f64 = self.buf[pos..pos + sub]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        let e1: f64 = self.buf[pos + sub..pos + 2 * sub]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        let is_transient = (e1 > 3.2 * e0 + 1e-6) || (e0 > 3.2 * e1 + 1e-6);

        // Prefix sum of squared samples over `[pos .. pos + p_max + len]` for O(1) window energy.
        let region_len = self.p_max + len;
        let region = &self.buf[pos..pos + region_len];
        let mut sq_prefix = Vec::with_capacity(region_len + 1);
        sq_prefix.push(0.0f64);
        let mut acc = 0.0f64;
        for &s in region {
            acc += (s as f64) * (s as f64);
            sq_prefix.push(acc);
        }

        // Stage 1: Coarse NCC scan (lag stride 3, inner sample stride 2).
        let mut coarse: Vec<(usize, f64)> =
            Vec::with_capacity((self.p_max - self.p_min) / 3 + 2);
        let mut max_r = f64::NEG_INFINITY;
        let mut max_idx = 0usize;
        let mut lag = self.p_min;
        while lag <= self.p_max {
            let mut dot = 0.0f32;
            let mut i = 0usize;
            while i < len {
                dot += region[i] * region[lag + i];
                i += 2;
            }
            // Energy of strided dot is ~0.5x full energy; scale dot by 2 to match sq_prefix.
            let e_cand = (sq_prefix[lag + len] - sq_prefix[lag]).max(1e-12);
            let r = (2.0 * (dot as f64)) / ((e_ref * e_cand).sqrt() + 1e-9);
            if r > max_r {
                max_r = r;
                max_idx = coarse.len();
            }
            coarse.push((lag, r));
            lag += 3;
        }

        // Octave-doubling guard: pick the FIRST local peak >= 90% of global max correlation
        // so we lock onto the shortest fundamental period T0 instead of 2*T0 or 3*T0.
        let chosen_coarse_lag = if max_r >= 0.60 && !coarse.is_empty() {
            let thresh = 0.90 * max_r;
            let mut idx = 0usize;
            let mut found = None;
            while idx < coarse.len() {
                if coarse[idx].1 >= thresh {
                    while idx + 1 < coarse.len() && coarse[idx + 1].1 >= coarse[idx].1 {
                        idx += 1;
                    }
                    found = Some(coarse[idx].0);
                    break;
                }
                idx += 1;
            }
            found.unwrap_or(coarse[max_idx].0)
        } else if !coarse.is_empty() {
            coarse[max_idx].0
        } else {
            self.p_min
        };

        // Stage 2: Exact sample-level refinement around `chosen_coarse_lag` (full stride 1).
        let lo = chosen_coarse_lag.saturating_sub(3).max(self.p_min);
        let hi = (chosen_coarse_lag + 3).min(self.p_max);
        let mut best_lag = chosen_coarse_lag.clamp(self.p_min, self.p_max);
        let mut best_ncc = f64::NEG_INFINITY;
        for cand_lag in lo..=hi {
            let cand = &region[cand_lag..cand_lag + len];
            let mut dot = 0.0f32;
            for (&a, &b) in ref_slice.iter().zip(cand.iter()) {
                dot += a * b;
            }
            let e_cand = (sq_prefix[cand_lag + len] - sq_prefix[cand_lag]).max(1e-12);
            let r = (dot as f64) / ((e_ref * e_cand).sqrt() + 1e-9);
            if r > best_ncc {
                best_ncc = r;
                best_lag = cand_lag;
            }
        }

        // Check envelope stability across the exact candidate periods A and B.
        let ea = (sq_prefix[best_lag] - sq_prefix[0]).max(1e-12);
        let eb: f64 = if 2 * best_lag <= region_len {
            (sq_prefix[2 * best_lag] - sq_prefix[best_lag]).max(1e-12)
        } else {
            self.buf[pos + best_lag..pos + 2 * best_lag]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .max(1e-12)
        };
        let ratio = eb / ea;
        let stable_envelope = (0.40..=2.50).contains(&ratio);

        FrameAnalysis::Speech {
            period: best_lag,
            ncc: best_ncc,
            is_transient,
            stable_envelope,
        }
    }
}

/// One-shot pitch-preserving TD-PICOLA time-stretching (`speed` in `[0.5, 2.0]`).
/// Returns an exact copy of `samples` when `(speed - 1.0).abs() <= 1e-3`.
pub fn time_stretch_wsola(samples: &[f32], sample_rate: u32, speed: f32) -> Vec<f32> {
    if samples.is_empty() || is_unity_speed(speed) {
        return samples.to_vec();
    }
    let mut stream = WsolaStream::new(sample_rate, speed);
    let mut out = stream.push(samples);
    out.extend_from_slice(&stream.finish());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_voiced_speech(sample_rate: u32, secs: f32, f0_hz: f32) -> Vec<f32> {
        let n = (sample_rate as f32 * secs) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sample_rate as f64;
            let f0 = f0_hz as f64;
            let env = 0.65 + 0.35 * (2.0 * PI * 2.5 * t).sin();
            let s = 0.45 * (2.0 * PI * f0 * t).sin()
                + 0.28 * (2.0 * PI * 2.0 * f0 * t + 0.3).sin()
                + 0.16 * (2.0 * PI * 3.0 * f0 * t + 0.7).sin()
                + 0.08 * (2.0 * PI * 4.0 * f0 * t + 1.1).sin();
            out.push((s * env) as f32);
        }
        out
    }

    fn estimate_pitch_period(samples: &[f32], min_lag: usize, max_lag: usize) -> usize {
        let mid = samples.len() / 2;
        let win = 2048usize.min(samples.len() / 4);
        let base = mid.saturating_sub(win / 2);
        let mut best_lag = min_lag;
        let mut best_corr = f64::NEG_INFINITY;
        for lag in min_lag..=max_lag {
            let mut dot = 0.0f64;
            let mut e1 = 0.0f64;
            let mut e2 = 0.0f64;
            for i in 0..win {
                let a = samples[base + i] as f64;
                let b = samples[base + i + lag] as f64;
                dot += a * b;
                e1 += a * a;
                e2 += b * b;
            }
            let corr = dot / ((e1 * e2).sqrt() + 1e-12);
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
        best_lag
    }

    fn max_sample_diff(xs: &[f32]) -> f32 {
        xs.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn unity_speed_is_bit_exact() {
        let src = synthetic_voiced_speech(48_000, 0.5, 140.0);
        let out = time_stretch_wsola(&src, 48_000, 1.0);
        assert_eq!(out, src);
    }

    #[test]
    fn duration_and_pitch_preserved_across_speeds() {
        let sr = 48_000u32;
        let f0 = 140.0f32;
        let expected_period = (sr as f32 / f0).round() as usize; // 343 samples
        let src = synthetic_voiced_speech(sr, 3.0, f0);
        let src_max_diff = max_sample_diff(&src);

        for speed in [0.5f32, 0.75, 0.8, 0.9, 1.15, 1.3, 1.5, 2.0] {
            let out = time_stretch_wsola(&src, sr, speed);
            assert!(out.iter().all(|v| v.is_finite()));
            let peak = out.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            assert!(peak <= 1.05, "unexpected clipping at speed={speed}: peak={peak}");

            let out_max_diff = max_sample_diff(&out);
            assert!(
                out_max_diff <= src_max_diff * 1.15,
                "click/discontinuity at speed={speed}: out_diff={out_max_diff} vs src_diff={src_max_diff}"
            );

            let expected_len = (src.len() as f64 / speed as f64) as isize;
            let err_samples = (out.len() as isize - expected_len).abs();
            assert!(
                err_samples <= 2400, // <= 50 ms on a 3s clip
                "duration mismatch at speed={speed}: got={} expected={} (err={err_samples})",
                out.len(),
                expected_len
            );

            let got_period = estimate_pitch_period(&out, 250, 450);
            assert!(
                (got_period as isize - expected_period as isize).abs() <= 2,
                "pitch drift at speed={speed}: got_period={got_period} expected={expected_period}"
            );
        }
    }

    #[test]
    fn slow_speed_protects_transients_and_has_no_discontinuities() {
        let sr = 48_000u32;
        // Build silence (100ms) + sharp consonant impulse burst (20ms) + voiced vowel (600ms)
        let mut src = vec![0.0f32; (sr / 10) as usize];
        let burst_len = (sr / 50) as usize;
        let mut lcg: u32 = 0x1234_5678;
        for i in 0..burst_len {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((lcg >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let env = (PI * (i as f64) / (burst_len as f64)).sin() as f32;
            src.push(noise * env * 0.45);
        }
        src.extend_from_slice(&synthetic_voiced_speech(sr, 0.6, 155.0));

        let src_max_diff = max_sample_diff(&src);
        for speed in [0.75f32, 0.80] {
            let out = time_stretch_wsola(&src, sr, speed);
            let out_max_diff = max_sample_diff(&out);
            assert!(
                out_max_diff <= src_max_diff * 1.05,
                "transient discontinuity at speed={speed}: out={out_max_diff} src={src_max_diff}"
            );
            // Output should be longer than input (~1/speed) and finite
            assert!(out.len() > (src.len() as f32 * 1.15) as usize);
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn streaming_matches_batch_bit_for_bit() {
        let sr = 48_000u32;
        let src = synthetic_voiced_speech(sr, 2.0, 160.0);
        for speed in [0.8f32, 1.3] {
            let batch = time_stretch_wsola(&src, sr, speed);
            let mut stream = WsolaStream::new(sr, speed);
            let mut streamed = Vec::new();
            let mut off = 0usize;
            let chunk_sizes = [311usize, 977, 1920, 4096, 512, 2345];
            let mut ci = 0usize;
            while off < src.len() {
                let take = chunk_sizes[ci % chunk_sizes.len()].min(src.len() - off);
                streamed.extend_from_slice(&stream.push(&src[off..off + take]));
                off += take;
                ci += 1;
            }
            streamed.extend_from_slice(&stream.finish());
            assert_eq!(
                streamed, batch,
                "streaming TD-PICOLA diverged from batch at speed={speed}"
            );
        }
    }
}
