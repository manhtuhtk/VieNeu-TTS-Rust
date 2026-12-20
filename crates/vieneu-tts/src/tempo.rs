//! Speaking-rate control.
//!
//! v3-Turbo has no duration predictor: it imitates the rhythm of the reference codes
//! (`ref_codes`) that come with each voice. Speed is therefore controlled in two layers:
//!
//! 1. **Prompt rate** — the reference clip is time-stretched before it is given to the
//!    model, which then *re-generates* the whole sentence at the new pace. Measured on
//!    v3-Turbo: stretching the reference by `r` changes the output rate by about
//!    `1 + 0.8 (r - 1)`, reliably for `r` in `0.75..=1.3` (output `0.8x..=1.24x`).
//! 2. **Residual DSP** — whatever the model cannot reach is applied afterwards with WSOLA
//!    ([`time_stretch`]), which changes duration without changing pitch.
//!
//! [`plan_speed`] splits a requested speed into those two factors.

/// Slowest speed accepted from users.
pub const MIN_SPEED: f32 = 0.5;
/// Fastest speed accepted from users.
pub const MAX_SPEED: f32 = 2.0;

/// Output-rate change per unit of reference stretch (measured on v3-Turbo).
pub const NATIVE_SLOPE: f32 = 0.8;
/// Reference stretch range within which the model follows the prompt rate.
pub const REF_STRETCH_MIN: f32 = 0.75;
pub const REF_STRETCH_MAX: f32 = 1.3;

/// How a requested speed is realised.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeedPlan {
    /// Speed after clamping to [`MIN_SPEED`]..=[`MAX_SPEED`].
    pub speed: f32,
    /// Time-stretch factor applied to the reference clip (>1 = faster).
    pub ref_stretch: f32,
    /// Factor left for WSOLA after the model's native change (>1 = faster).
    pub residual: f32,
}

impl SpeedPlan {
    pub fn is_identity(&self) -> bool {
        self.ref_stretch == 1.0 && self.residual == 1.0
    }

    /// Rate the model reaches by itself from the stretched reference.
    pub fn native_rate(&self) -> f32 {
        self.speed / self.residual
    }
}

/// Clamps a user speed into the supported range; non-finite values mean `1.0`.
pub fn clamp_speed(speed: f32) -> f32 {
    if !speed.is_finite() {
        return 1.0;
    }
    speed.clamp(MIN_SPEED, MAX_SPEED)
}

/// Splits `speed` into a reference stretch and a residual DSP factor.
pub fn plan_speed(speed: f32) -> SpeedPlan {
    let speed = clamp_speed(speed);
    if (speed - 1.0).abs() < 0.01 {
        return SpeedPlan {
            speed: 1.0,
            ref_stretch: 1.0,
            residual: 1.0,
        };
    }
    let ref_stretch = (1.0 + (speed - 1.0) / NATIVE_SLOPE).clamp(REF_STRETCH_MIN, REF_STRETCH_MAX);
    let native = 1.0 + NATIVE_SLOPE * (ref_stretch - 1.0);
    let mut residual = speed / native;
    if (residual - 1.0).abs() < 0.01 {
        residual = 1.0;
    }
    SpeedPlan {
        speed,
        ref_stretch,
        residual,
    }
}

/// Changes the duration of `samples` by `1/speed` without changing pitch (WSOLA).
/// `speed > 1` makes the audio shorter (faster).
pub fn time_stretch(samples: &[f32], sr: u32, speed: f32) -> Vec<f32> {
    if samples.is_empty() || !speed.is_finite() || speed <= 0.0 || (speed - 1.0).abs() < 1e-4 {
        return samples.to_vec();
    }
    let out_len = (samples.len() as f64 / speed as f64).round() as usize;
    // 30 ms Hann frames, 50% overlap, ±10 ms alignment search.
    let win = (((sr as f64) * 0.030) as usize / 2 * 2).max(16);
    let hop = win / 2;
    let tol = ((sr as f64) * 0.010) as isize;
    if samples.len() < 2 * win {
        return linear_resample(samples, out_len);
    }

    let window: Vec<f32> = (0..win)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / win as f32).cos())
        .collect();
    let at = |i: isize| -> f32 {
        if i >= 0 && (i as usize) < samples.len() {
            samples[i as usize]
        } else {
            0.0
        }
    };

    let mut out = vec![0.0f32; out_len + win];
    let mut wsum = vec![0.0f32; out_len + win];
    let mut prev: isize = 0;
    let mut k = 0usize;
    while k * hop < out_len {
        let pos = if k == 0 {
            0
        } else {
            let nominal = (k as f64 * hop as f64 * speed as f64).round() as isize;
            best_alignment(&at, prev + hop as isize, nominal, tol, win)
        };
        let o = k * hop;
        for i in 0..win {
            out[o + i] += at(pos + i as isize) * window[i];
            wsum[o + i] += window[i];
        }
        prev = pos;
        k += 1;
    }
    out.truncate(out_len);
    for (v, w) in out.iter_mut().zip(wsum.iter()) {
        if *w > 1e-6 {
            *v /= *w;
        }
    }
    out
}

/// Offset near `nominal` whose frame best continues the waveform that follows `natural`
/// (normalised cross-correlation; coarse search on a decimated grid, then refined).
fn best_alignment(
    at: &impl Fn(isize) -> f32,
    natural: isize,
    nominal: isize,
    tol: isize,
    win: usize,
) -> isize {
    let score = |cand: isize, stride: usize| -> f32 {
        let (mut dot, mut energy) = (0.0f32, 0.0f32);
        let mut i = 0usize;
        while i < win {
            let c = at(cand + i as isize);
            dot += c * at(natural + i as isize);
            energy += c * c;
            i += stride;
        }
        if energy <= 1e-12 {
            f32::MIN
        } else {
            dot / energy.sqrt()
        }
    };
    let mut best = nominal;
    let mut best_score = f32::MIN;
    let mut d = -tol;
    while d <= tol {
        let s = score(nominal + d, 4);
        if s > best_score {
            best_score = s;
            best = nominal + d;
        }
        d += 2;
    }
    let coarse = best;
    best_score = f32::MIN;
    for d in -2..=2 {
        let s = score(coarse + d, 1);
        if s > best_score {
            best_score = s;
            best = coarse + d;
        }
    }
    best
}

fn linear_resample(samples: &[f32], out_len: usize) -> Vec<f32> {
    if out_len == 0 || samples.is_empty() {
        return Vec::new();
    }
    let step = if out_len > 1 {
        (samples.len() - 1) as f64 / (out_len - 1) as f64
    } else {
        0.0
    };
    (0..out_len)
        .map(|i| {
            let x = i as f64 * step;
            let j = x.floor() as usize;
            let f = (x - j as f64) as f32;
            let a = samples[j];
            let b = samples[(j + 1).min(samples.len() - 1)];
            a + (b - a) * f
        })
        .collect()
}

/// Time-stretches `samples` so that the result has exactly `target_len` samples.
pub fn fit_to_length(samples: &[f32], sr: u32, target_len: usize) -> Vec<f32> {
    if target_len == 0 || samples.is_empty() {
        return vec![0.0; target_len];
    }
    let mut out = time_stretch(samples, sr, samples.len() as f32 / target_len as f32);
    out.resize(target_len, 0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const SR: u32 = 48_000;

    fn sine(freq: f32, secs: f32) -> Vec<f32> {
        let n = (SR as f32 * secs) as usize;
        (0..n)
            .map(|i| 0.5 * (2.0 * PI * freq * i as f32 / SR as f32).sin())
            .collect()
    }

    /// Speech-like test signal: a harmonic tone whose loudness and pitch both move.
    fn speechlike(secs: f32) -> Vec<f32> {
        let n = (SR as f32 * secs) as usize;
        let mut phase = 0.0f32;
        (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                let f0 = 140.0 + 40.0 * (2.0 * PI * 0.7 * t).sin();
                phase += 2.0 * PI * f0 / SR as f32;
                let env = 0.5 + 0.5 * (2.0 * PI * 3.0 * t).sin().abs();
                env * (0.5 * phase.sin() + 0.25 * (2.0 * phase).sin() + 0.12 * (3.0 * phase).sin())
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// Frequency estimated from rising zero crossings in the middle 60% of the signal.
    fn zero_cross_freq(x: &[f32]) -> f32 {
        let a = x.len() / 5;
        let b = x.len() - a;
        let mut first = None;
        let mut last = 0usize;
        let mut count = 0usize;
        for i in a..b - 1 {
            if x[i] <= 0.0 && x[i + 1] > 0.0 {
                if first.is_none() {
                    first = Some(i);
                } else {
                    count += 1;
                }
                last = i;
            }
        }
        count as f32 * SR as f32 / (last - first.unwrap()) as f32
    }

    fn max_step(x: &[f32]) -> f32 {
        x.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn plan_identity_at_normal_speed() {
        let p = plan_speed(1.0);
        assert!(p.is_identity(), "{p:?}");
    }

    #[test]
    fn plan_uses_only_the_model_inside_native_range() {
        let p = plan_speed(1.2);
        assert!((p.ref_stretch - 1.25).abs() < 1e-4, "{p:?}");
        assert_eq!(p.residual, 1.0, "{p:?}");
        let p = plan_speed(0.85);
        assert!((p.ref_stretch - 0.8125).abs() < 1e-4, "{p:?}");
        assert_eq!(p.residual, 1.0, "{p:?}");
    }

    #[test]
    fn plan_leaves_the_rest_to_dsp_outside_native_range() {
        let p = plan_speed(1.6);
        assert_eq!(p.ref_stretch, REF_STRETCH_MAX);
        assert!((p.residual - 1.6 / 1.24).abs() < 1e-3, "{p:?}");
        let p = plan_speed(0.6);
        assert_eq!(p.ref_stretch, REF_STRETCH_MIN);
        assert!((p.residual - 0.6 / 0.8).abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn plan_reports_the_rate_the_model_reaches_natively() {
        assert!((plan_speed(1.2).native_rate() - 1.2).abs() < 1e-4);
        assert!((plan_speed(1.6).native_rate() - 1.24).abs() < 1e-4);
        assert!((plan_speed(0.6).native_rate() - 0.8).abs() < 1e-4);
        assert_eq!(plan_speed(1.0).native_rate(), 1.0);
    }

    #[test]
    fn plan_clamps_out_of_range_speeds() {
        assert_eq!(plan_speed(3.0).speed, MAX_SPEED);
        assert_eq!(plan_speed(0.1).speed, MIN_SPEED);
        assert!(plan_speed(f32::NAN).is_identity());
    }

    #[test]
    fn stretch_is_identity_at_speed_one() {
        let x = speechlike(1.0);
        assert_eq!(time_stretch(&x, SR, 1.0), x);
    }

    #[test]
    fn stretch_changes_length_by_inverse_speed() {
        let x = speechlike(2.0);
        for speed in [0.5f32, 0.8, 1.25, 2.0] {
            let y = time_stretch(&x, SR, speed);
            let want = x.len() as f32 / speed;
            assert!(
                (y.len() as f32 - want).abs() <= 1.0,
                "speed {speed}: got {} samples, want {want}",
                y.len()
            );
        }
    }

    #[test]
    fn stretch_preserves_pitch() {
        let x = sine(220.0, 1.5);
        for speed in [0.7f32, 1.5] {
            let f = zero_cross_freq(&time_stretch(&x, SR, speed));
            assert!((f - 220.0).abs() < 2.2, "speed {speed}: {f} Hz");
        }
    }

    #[test]
    fn stretch_preserves_loudness() {
        for x in [sine(220.0, 1.5), speechlike(2.0)] {
            for speed in [0.6f32, 1.4] {
                let ratio = rms(&time_stretch(&x, SR, speed)) / rms(&x);
                assert!(
                    (0.9..1.1).contains(&ratio),
                    "speed {speed}: rms ratio {ratio}"
                );
            }
        }
    }

    #[test]
    fn stretch_does_not_click() {
        let x = sine(220.0, 1.5);
        for speed in [0.6f32, 1.4, 2.0] {
            let y = time_stretch(&x, SR, speed);
            assert!(
                max_step(&y) <= 1.2 * max_step(&x),
                "speed {speed}: jump {}",
                max_step(&y)
            );
        }
    }

    #[test]
    fn stretch_handles_empty_and_tiny_input() {
        assert!(time_stretch(&[], SR, 1.5).is_empty());
        let tiny = vec![0.1f32; 100];
        assert_eq!(time_stretch(&tiny, SR, 2.0).len(), 50);
    }

    #[test]
    fn fit_to_length_is_exact() {
        let x = speechlike(1.3);
        for target in [40_000usize, 62_400, 90_001] {
            assert_eq!(fit_to_length(&x, SR, target).len(), target);
        }
        assert!(fit_to_length(&x, SR, 0).is_empty());
    }
}
