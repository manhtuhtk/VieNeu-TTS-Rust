//! Synthesis options shared by every front-end (CLI flags, HTTP API JSON / multipart,
//! `worker` JSON-lines), so the three accept the same knobs with the same ranges.
//!
//! Every numeric knob is clamped into its range (never rejected); a value of the wrong
//! type (text where a number is expected) is an error.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::engine::{SynthParams, VoiceProfile};
use crate::prosody::{ProsodyMode, SpanEmotion, StyleChoice};

/// OpenAI TTS voice names mapped to built-in Vietnamese voices.
pub const OPENAI_VOICE_ALIASES: &[(&str, &str)] = &[
    ("alloy", "Hải Đăng"),
    ("echo", "Minh Đức"),
    ("fable", "Thanh Bình"),
    ("onyx", "Đức Trí"),
    ("nova", "Ngọc Huyền"),
    ("shimmer", "Mai Anh"),
];

/// Map an OpenAI voice name (`alloy`, `nova`, ...) to its built-in voice; any other
/// name is returned unchanged.
pub fn map_openai_voice_alias(voice: &str) -> &str {
    OPENAI_VOICE_ALIASES
        .iter()
        .find(|(alias, _)| voice.eq_ignore_ascii_case(alias))
        .map(|(_, mapped)| *mapped)
        .unwrap_or(voice)
}

/// Folder of saved cloned voices (`<home>/voices/<id>.json`).
pub fn voices_dir(home: &Path) -> PathBuf {
    home.join("voices")
}

/// A saved-voice id: 1–64 ASCII letters, digits, `-` or `_`.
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

/// Load the saved cloned voice `<home>/voices/<id>.json`, if `voice` is a valid id and
/// the file exists.
pub fn load_saved_voice(home: &Path, voice: &str) -> Option<VoiceProfile> {
    let id = sanitize_voice_id(voice).ok()?;
    let path = voices_dir(home).join(format!("{id}.json"));
    if !path.is_file() {
        return None;
    }
    VoiceProfile::load_from_file(&path).ok()
}

/// Optional overrides of [`SynthParams`] plus the seed. Field names are snake_case
/// (HTTP API); the `worker` protocol's camelCase names are accepted as aliases.
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct SynthOverrides {
    pub temperature: Option<f32>,
    #[serde(alias = "topK")]
    pub top_k: Option<usize>,
    #[serde(alias = "topP")]
    pub top_p: Option<f32>,
    #[serde(alias = "repetitionPenalty")]
    pub repetition_penalty: Option<f32>,
    #[serde(alias = "repetitionWindow")]
    pub repetition_window: Option<usize>,
    #[serde(alias = "maxNewFrames")]
    pub max_new_frames: Option<usize>,
    #[serde(alias = "maxChars")]
    pub max_chars: Option<usize>,
    #[serde(alias = "babbleRetries")]
    pub babble_retries: Option<usize>,
    /// Number of candidates scored by SECS speaker-similarity reranking for cloned voices
    /// on v3-Turbo (1–4, default 4; 1 disables reranking for lower latency).
    #[serde(alias = "cloneCandidates")]
    pub clone_candidates: Option<usize>,
    pub denoise: Option<bool>,
    #[serde(alias = "useRefCodes")]
    pub use_ref_codes: Option<bool>,
    pub seed: Option<u64>,
    /// Speaking rate (0.5–2.0, default 1.0; native duration scaling on v3-Nano,
    /// pitch-preserving WSOLA time-stretching on v3-Turbo).
    pub speed: Option<f32>,
    /// v3-Nano flow-matching steps.
    pub steps: Option<usize>,
    /// v3-Nano classifier-free guidance.
    pub cfg: Option<f32>,
    /// v3-Nano sway sampling coefficient.
    pub sway: Option<f32>,
    /// Context-aware prosody mode (`auto` [default], `expressive`, `off`).
    pub prosody: Option<ProsodyMode>,
    /// Speaking style override (`auto` [default], `tu_nhien`, `tin_tuc`, `doc_truyen`).
    pub style: Option<StyleChoice>,
    /// [Experimental] Global span emotion override (`neutral`, `happy`, `sad`, `angry`, `urgent`,
    /// `whisper`, `story`, `horror`, `serious`).
    pub emotion: Option<SpanEmotion>,
    /// [Experimental] How far `happy` / `sad` / `angry` / `urgent` move the speaker embedding
    /// on v3-Turbo (0–2, default 1.0; 0 keeps the neutral voice).
    #[serde(alias = "emotionStrength")]
    pub emotion_strength: Option<f32>,
    /// [Experimental] Emotion reference (`preset`, saved `<id>`, `.json`, or audio file). Its
    /// `ref_codes` / `nano_style` replace the active voice's reference prompt and, on
    /// v3-Turbo, its speaker embedding is blended into the active voice's.
    #[serde(alias = "emotionRef")]
    pub emotion_ref: Option<String>,
    /// [Experimental] Share of the emotion reference's speaker embedding in that blend
    /// (0–1), or `auto`: 1.0 for a reference of the same speaker, down to 0.35 for a
    /// different speaker. `auto` is also what applies when nothing sets a weight; saying it
    /// explicitly replaces a weight set by an outer layer (server default, request options).
    #[serde(alias = "emotionRefWeight", deserialize_with = "de_ref_weight")]
    pub emotion_ref_weight: Option<RefWeight>,
}

/// How much of the `--emotion-ref` speaker embedding to blend in, as a caller asked for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefWeight {
    /// Choose from how alike the two voices are.
    Auto,
    Fixed(f32),
}

impl RefWeight {
    fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        raw.parse::<f32>().ok().map(Self::Fixed)
    }
}

/// A weight given as a number, or as the word `auto`. JSON `null` leaves it unset.
fn de_ref_weight<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<RefWeight>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        Num(f32),
        Text(String),
    }
    match Option::<Raw>::deserialize(de)? {
        None => Ok(None),
        Some(Raw::Num(v)) => Ok(Some(RefWeight::Fixed(v))),
        Some(Raw::Text(t)) => RefWeight::parse(&t).map(Some).ok_or_else(|| {
            serde::de::Error::custom(format!("emotion_ref_weight phải là số 0–1 hoặc \"auto\" (nhận `{t}`)"))
        }),
    }
}

/// Ranges of the numeric knobs (inclusive). Single source for every front-end.
pub mod range {
    pub const TEMPERATURE: (f32, f32) = (0.0, 1.5);
    pub const TOP_K: (usize, usize) = (0, 100);
    pub const TOP_P: (f32, f32) = (0.1, 1.0);
    pub const REPETITION_PENALTY: (f32, f32) = (1.0, 2.0);
    pub const REPETITION_WINDOW: (usize, usize) = (0, 256);
    pub const MAX_NEW_FRAMES: (usize, usize) = (50, 1200);
    pub const MAX_CHARS: (usize, usize) = (60, 400);
    pub const BABBLE_RETRIES: (usize, usize) = (0, 3);
    pub const CLONE_CANDIDATES: (usize, usize) = (1, 4);
    pub const SPEED: (f32, f32) = (0.5, 2.0);
    pub const STEPS: (usize, usize) = (1, 64);
    pub const CFG: (f32, f32) = (0.0, 10.0);
    pub const SWAY: (f32, f32) = (-2.0, 2.0);
    pub const EMOTION_STRENGTH: (f32, f32) = (0.0, 2.0);
    pub const EMOTION_REF_WEIGHT: (f32, f32) = (0.0, 1.0);
}

fn clamp_f(v: f32, (lo, hi): (f32, f32)) -> f32 {
    if v.is_nan() { lo } else { v.clamp(lo, hi) }
}

fn clamp_u(v: usize, (lo, hi): (usize, usize)) -> usize {
    v.clamp(lo, hi)
}

fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("giá trị `{other}` không phải true/false")),
    }
}

fn normalize_emotion_ref_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        None
    } else {
        Some(trimmed.to_string())
    }
}

impl SynthOverrides {
    /// `base` with every set override applied (clamped into its range).
    pub fn apply(&self, base: &SynthParams) -> SynthParams {
        let mut p = base.clone();
        if let Some(v) = self.temperature {
            p.temperature = clamp_f(v, range::TEMPERATURE);
        }
        if let Some(v) = self.top_k {
            p.top_k = clamp_u(v, range::TOP_K);
        }
        if let Some(v) = self.top_p {
            p.top_p = clamp_f(v, range::TOP_P);
        }
        if let Some(v) = self.repetition_penalty {
            p.repetition_penalty = clamp_f(v, range::REPETITION_PENALTY);
        }
        if let Some(v) = self.repetition_window {
            p.repetition_window = clamp_u(v, range::REPETITION_WINDOW);
        }
        if let Some(v) = self.max_new_frames {
            p.max_new_frames = clamp_u(v, range::MAX_NEW_FRAMES);
        }
        if let Some(v) = self.max_chars {
            p.max_chars = clamp_u(v, range::MAX_CHARS);
        }
        if let Some(v) = self.babble_retries {
            p.babble_retries = clamp_u(v, range::BABBLE_RETRIES);
        }
        if let Some(v) = self.clone_candidates {
            p.clone_candidates = clamp_u(v, range::CLONE_CANDIDATES);
        }
        if let Some(v) = self.denoise {
            p.denoise = v;
        }
        if let Some(v) = self.use_ref_codes {
            p.use_ref_codes = v;
        }
        if let Some(v) = self.speed {
            p.nano_speed = clamp_f(v, range::SPEED);
        }
        if let Some(v) = self.steps {
            p.nano_steps = clamp_u(v, range::STEPS);
        }
        if let Some(v) = self.cfg {
            p.nano_cfg = clamp_f(v, range::CFG);
        }
        if let Some(v) = self.sway {
            p.nano_sway = clamp_f(v, range::SWAY);
        }
        if let Some(v) = self.prosody {
            p.prosody_mode = v;
        }
        if let Some(v) = self.style {
            p.style_override = v;
        }
        if let Some(v) = self.emotion {
            p.emotion_override = v;
        }
        if let Some(v) = self.emotion_strength {
            p.emotion_strength = clamp_f(v, range::EMOTION_STRENGTH);
        }
        if let Some(ref v) = self.emotion_ref {
            p.emotion_ref = normalize_emotion_ref_str(v);
        }
        match self.emotion_ref_weight {
            Some(RefWeight::Fixed(v)) => p.emotion_ref_weight = Some(clamp_f(v, range::EMOTION_REF_WEIGHT)),
            Some(RefWeight::Auto) => p.emotion_ref_weight = None,
            None => {}
        }
        p
    }

    /// Every override set in `other` replaces the one here.
    pub fn merge(&mut self, other: &SynthOverrides) {
        macro_rules! take {
            ($($f:ident),*) => { $( if other.$f.is_some() { self.$f = other.$f; } )* };
        }
        take!(
            temperature, top_k, top_p, repetition_penalty, repetition_window, max_new_frames,
            max_chars, babble_retries, clone_candidates, denoise, use_ref_codes, seed, speed,
            steps, cfg, sway, prosody, style, emotion, emotion_strength, emotion_ref_weight
        );
        if let Some(ref v) = other.emotion_ref {
            self.emotion_ref = Some(v.clone());
        }
    }

    /// Set one knob from text (HTTP multipart fields, CLI flags). `name` is the
    /// snake_case field name, its camelCase alias, or a CLI spelling (`temp`,
    /// `top-k`, `rep-penalty`, `rep-window`, ...). Returns `Ok(false)` for an unknown name.
    pub fn set_from_str(&mut self, name: &str, raw: &str) -> Result<bool, String> {
        let key = name.trim().trim_start_matches('-').replace('-', "_");
        let v = raw.trim();
        let num_err = |kind: &str| format!("`{name}` phải là {kind} (nhận `{v}`).");
        macro_rules! float {
            ($f:ident) => {
                self.$f = Some(v.parse::<f32>().map_err(|_| num_err("số thực"))?)
            };
        }
        macro_rules! int {
            ($f:ident) => {
                self.$f = Some(v.parse::<usize>().map_err(|_| num_err("số nguyên không âm"))?)
            };
        }
        match key.as_str() {
            "temperature" | "temp" => float!(temperature),
            "top_k" | "topK" => int!(top_k),
            "top_p" | "topP" => float!(top_p),
            "repetition_penalty" | "repetitionPenalty" | "rep_penalty" => float!(repetition_penalty),
            "repetition_window" | "repetitionWindow" | "rep_window" => int!(repetition_window),
            "max_new_frames" | "maxNewFrames" => int!(max_new_frames),
            "max_chars" | "maxChars" => int!(max_chars),
            "babble_retries" | "babbleRetries" => int!(babble_retries),
            "clone_candidates" | "cloneCandidates" => int!(clone_candidates),
            "speed" => float!(speed),
            "steps" => int!(steps),
            "cfg" => float!(cfg),
            "sway" => float!(sway),
            "seed" => {
                self.seed = Some(v.parse::<u64>().map_err(|_| num_err("số nguyên không âm"))?)
            }
            "denoise" => self.denoise = Some(parse_bool(v).map_err(|e| format!("`{name}`: {e}"))?),
            "use_ref_codes" | "useRefCodes" => {
                self.use_ref_codes = Some(parse_bool(v).map_err(|e| format!("`{name}`: {e}"))?)
            }
            "prosody" => self.prosody = Some(ProsodyMode::parse(v)?),
            "style" => self.style = Some(StyleChoice::parse(v)?),
            "emotion" => self.emotion = Some(SpanEmotion::parse(v)?),
            "emotion_strength" | "emotionStrength" => float!(emotion_strength),
            "emotion_ref" | "emotionRef" => self.emotion_ref = Some(v.to_string()),
            "emotion_ref_weight" | "emotionRefWeight" => {
                // `auto` = automatic weight (same speaker 1.0 … other speaker 0.35).
                self.emotion_ref_weight = Some(RefWeight::parse(v).ok_or_else(|| num_err("số thực hoặc `auto`"))?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_snake_and_camel_names_and_clamping() {
        let snake: SynthOverrides =
            serde_json::from_str(r#"{"top_k": 500, "max_chars": 10, "temperature": 0.6}"#).unwrap();
        let camel: SynthOverrides =
            serde_json::from_str(r#"{"topK": 500, "maxChars": 10, "temperature": 0.6}"#).unwrap();
        assert_eq!(snake, camel);
        let p = snake.apply(&SynthParams::default());
        assert_eq!(p.top_k, 100);
        assert_eq!(p.max_chars, 60);
        assert!((p.temperature - 0.6).abs() < 1e-6);
        // Unknown fields (e.g. OpenAI's `instructions`) are ignored.
        assert!(serde_json::from_str::<SynthOverrides>(r#"{"instructions": "calm"}"#).is_ok());
        // Wrong type is an error.
        assert!(serde_json::from_str::<SynthOverrides>(r#"{"top_k": "many"}"#).is_err());
    }

    #[test]
    fn text_setter_and_merge() {
        let mut o = SynthOverrides::default();
        assert!(o.set_from_str("--temp", "0.7").unwrap());
        assert!(o.set_from_str("top-k", "30").unwrap());
        assert!(o.set_from_str("rep_penalty", "1.3").unwrap());
        assert!(o.set_from_str("denoise", "false").unwrap());
        assert!(!o.set_from_str("bogus", "1").unwrap());
        assert!(o.set_from_str("top_k", "-1").is_err());
        let mut req = SynthOverrides { top_k: Some(10), ..Default::default() };
        let mut base = o.clone();
        base.merge(&req);
        assert_eq!(base.top_k, Some(10));
        assert_eq!(base.temperature, Some(0.7));
        req.merge(&SynthOverrides::default());
        assert_eq!(req.top_k, Some(10));
    }

    #[test]
    fn emotion_strength_and_ref_weight_options() {
        let base = SynthParams::default();
        assert_eq!(base.emotion_strength, 1.0);
        assert_eq!(base.emotion_ref_weight, None);

        let mut o = SynthOverrides::default();
        assert!(o.set_from_str("--emotion", "giận").unwrap());
        assert!(o.set_from_str("--emotion-strength", "1.5").unwrap());
        assert!(o.set_from_str("--emotion-ref-weight", "0.7").unwrap());
        let p = o.apply(&base);
        assert_eq!(p.emotion_override, SpanEmotion::Angry);
        assert!((p.emotion_strength - 1.5).abs() < 1e-6);
        assert_eq!(p.emotion_ref_weight, Some(0.7));

        // Clamped into range, never rejected; text is an error.
        assert!(o.set_from_str("emotion_strength", "9").unwrap());
        assert!(o.set_from_str("emotionRefWeight", "3").unwrap());
        let p = o.apply(&base);
        assert_eq!(p.emotion_strength, 2.0);
        assert_eq!(p.emotion_ref_weight, Some(1.0));
        assert!(o.set_from_str("--emotion-strength", "strong").is_err());

        // `auto` returns the reference weight to automatic.
        assert!(o.set_from_str("--emotion-ref-weight", "auto").unwrap());
        assert_eq!(o.apply(&base).emotion_ref_weight, None);

        // JSON: snake_case and the worker's camelCase.
        let snake: SynthOverrides =
            serde_json::from_str(r#"{"emotion_strength": 0.5, "emotion_ref_weight": 0.2}"#).unwrap();
        let camel: SynthOverrides =
            serde_json::from_str(r#"{"emotionStrength": 0.5, "emotionRefWeight": 0.2}"#).unwrap();
        assert_eq!(snake, camel);
        let mut merged = SynthOverrides::default();
        merged.merge(&snake);
        let p = merged.apply(&base);
        assert!((p.emotion_strength - 0.5).abs() < 1e-6);
        assert_eq!(p.emotion_ref_weight, Some(0.2));

        let auto: SynthOverrides = serde_json::from_str(r#"{"emotionRefWeight": "auto"}"#).unwrap();
        assert_eq!(auto.emotion_ref_weight, Some(RefWeight::Auto));
        let null: SynthOverrides = serde_json::from_str(r#"{"emotion_ref_weight": null}"#).unwrap();
        assert_eq!(null.emotion_ref_weight, None);
        assert!(serde_json::from_str::<SynthOverrides>(r#"{"emotion_ref_weight": "nhiều"}"#).is_err());

        // An explicit `auto` replaces a weight set by an outer layer; leaving it out does not.
        let mut layered = SynthOverrides::default();
        layered.set_from_str("emotion_ref_weight", "0.8").unwrap();
        let mut keep = layered.clone();
        keep.merge(&null);
        assert_eq!(keep.apply(&base).emotion_ref_weight, Some(0.8));
        layered.merge(&auto);
        assert_eq!(layered.apply(&base).emotion_ref_weight, None);
    }

    #[test]
    fn prosody_style_and_emotion_parsing() {
        let mut o = SynthOverrides::default();
        assert!(o.set_from_str("--prosody", "expressive").unwrap());
        assert!(o.set_from_str("--style", "doc_truyen").unwrap());
        assert!(o.set_from_str("--emotion", "buồn").unwrap());
        assert!(o.set_from_str("--emotion-ref", "thien_minh").unwrap());
        assert!(o.set_from_str("--prosody", "bogus").is_err());
        assert!(o.set_from_str("--style", "bogus").is_err());
        assert!(o.set_from_str("--emotion", "bogus").is_err());

        let p = o.apply(&SynthParams::default());
        assert_eq!(p.prosody_mode, ProsodyMode::Expressive);
        assert_eq!(p.style_override, StyleChoice::DocTruyen);
        assert_eq!(p.emotion_override, SpanEmotion::Sad);
        assert_eq!(p.emotion_ref.as_deref(), Some("thien_minh"));

        let from_json: SynthOverrides = serde_json::from_str(
            r#"{"prosody": false, "style": "tin_tuc", "emotion": "thì thầm", "emotionRef": "adam_bua"}"#,
        )
        .unwrap();
        let pj = from_json.apply(&SynthParams::default());
        assert_eq!(pj.prosody_mode, ProsodyMode::Off);
        assert_eq!(pj.style_override, StyleChoice::TinTuc);
        assert_eq!(pj.emotion_override, SpanEmotion::Whisper);
        assert_eq!(pj.emotion_ref.as_deref(), Some("adam_bua"));

        let mut merged = o.clone();
        let clear = SynthOverrides {
            emotion_ref: Some("none".to_string()),
            ..Default::default()
        };
        merged.merge(&clear);
        assert_eq!(merged.apply(&SynthParams::default()).emotion_ref, None);
    }

    #[test]
    fn openai_alias_mapping() {
        assert_eq!(map_openai_voice_alias("Alloy"), "Hải Đăng");
        assert_eq!(map_openai_voice_alias("hai_dang"), "hai_dang");
    }

    #[test]
    fn clone_candidates_parsing_clamping_and_merge() {
        let base = SynthParams::default();
        assert_eq!(base.clone_candidates, 4);

        let snake: SynthOverrides = serde_json::from_str(r#"{"clone_candidates": 2}"#).unwrap();
        let camel: SynthOverrides = serde_json::from_str(r#"{"cloneCandidates": 2}"#).unwrap();
        assert_eq!(snake, camel);
        assert_eq!(snake.apply(&base).clone_candidates, 2);

        let mut o = SynthOverrides::default();
        assert!(o.set_from_str("--clone-candidates", "1").unwrap());
        assert_eq!(o.apply(&base).clone_candidates, 1);

        assert!(o.set_from_str("clone_candidates", "0").unwrap());
        assert_eq!(o.apply(&base).clone_candidates, 1);

        assert!(o.set_from_str("cloneCandidates", "9").unwrap());
        assert_eq!(o.apply(&base).clone_candidates, 4);

        assert!(o.set_from_str("--clone-candidates", "four").is_err());
        assert!(o.set_from_str("--clone-candidates", "-1").is_err());
        assert!(serde_json::from_str::<SynthOverrides>(r#"{"clone_candidates": "four"}"#).is_err());

        let mut outer = SynthOverrides {
            clone_candidates: Some(1),
            ..Default::default()
        };
        outer.merge(&SynthOverrides::default());
        assert_eq!(outer.apply(&base).clone_candidates, 1);
        outer.merge(&SynthOverrides {
            clone_candidates: Some(3),
            ..Default::default()
        });
        assert_eq!(outer.apply(&base).clone_candidates, 3);
    }
}
