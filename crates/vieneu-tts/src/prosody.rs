//! Context-aware prosody director ("Ngữ cảnh -> Ngữ điệu"), multi-layer emotion
//! tag parser, 8-level contextual pause topology, and phase-safe acoustic contour
//! shaping for VieNeu-TTS (`v3-Turbo` Candle/ONNX & `v3-Nano`).
//!
//! Architecture:
//! 1. **Neural Style Conditioning (`<|style_0..2|>`)**:
//!    `v3-Turbo` ships three trained speaking-style tokens (`16 = tu_nhien`,
//!    `17 = tin_tuc`, `18 = doc_truyen`). Each chunk receives a convex style
//!    weight vector `[w_tu_nhien, w_tin_tuc, w_doc_truyen]` blended on the
//!    L2-norm sphere in `VieNeuEngine::embed_rows_with_style`.
//! 2. **Multi-Layer Emotion & Cue Lexicon**:
//!    - Inline neural events (`<|emotion_1..3|>`) with expanded Vietnamese & English
//!      aliases (`[cười]`, `[khúc khích]`, `[thở dài]`, `[haizz]`, `[hắng giọng]`...).
//!    - Inline spoken Vietnamese conversational cues (`[ừm]`, `[ờ]`, `[ồ]`, `[á]`,
//!      `[suỵt]`, `[nức nở]`) rendered in-voice with calibrated micro-pauses.
//!    - Explicit silence breaks (`[nghỉ]`, `[nghỉ 0.8s]`, `[pause:500ms]`).
//!    - Span emotion states (`[vui]`, `[buồn]`, `[thì thầm]`, `[kể chuyện]`,
//!      `[trang trọng]`, `[gấp gáp]`, `[bình thường]`) coordinating neural style,
//!      sampling expressiveness, TD-PICOLA micro-tempo, pause rhythm, and gentle
//!      acoustic contour shaping.
//!    - Strictly whitelist-matched: ordinary bracketed prose (`[1]`, `[TP.HCM]`)
//!      is left untouched for normal G2P reading.
//! 3. **Auto-Context Prosody (`ProsodyMode::Auto` / `Expressive`)**:
//!    Inspects raw Vietnamese text before G2P punctuation folding to detect dialogue
//!    turns, questions, exclamations, ellipses (`…`), reflective/narrative prose,
//!    data/news sentences, and parenthetical asides, giving multi-beat text
//!    natural cadence contrast without hurting uniform-paragraph throughput.

use regex::Regex;
use serde::Deserialize;
use std::sync::OnceLock;

use crate::engine::{SeaG2pPipeline, apply_punc_norm, split_into_sentences};

// ============================================================================
// 1. Public Mode, Style, Emotion & Acoustic Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProsodyMode {
    /// Context-aware prosody enabled by default with natural, subtle modulation.
    #[default]
    Auto,
    /// Stronger stylistic, rhythmic, and dynamic contrast for storytelling / video.
    Expressive,
    /// Legacy flat chunking (no automatic context shifts; explicit tags still work).
    Off,
}

impl ProsodyMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_lowercase().as_str() {
            "auto" | "on" | "true" | "1" | "default" => Ok(Self::Auto),
            "expressive" | "vivid" | "dramatic" | "high" | "manh" | "mạnh" => Ok(Self::Expressive),
            "off" | "none" | "false" | "0" | "flat" | "tat" | "tắt" => Ok(Self::Off),
            other => Err(format!(
                "`prosody` không hợp lệ: `{other}` (chọn: auto, expressive, off)."
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Expressive => "expressive",
            Self::Off => "off",
        }
    }
}

impl<'de> Deserialize<'de> for ProsodyMode {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Bool(true) => Ok(Self::Auto),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            serde_json::Value::String(s) => Self::parse(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "`prosody` phải là chuỗi (auto/expressive/off) hoặc true/false (nhận {other})."
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StyleChoice {
    /// Follow the preset voice's native style and context director.
    #[default]
    Auto,
    /// `<|style_0|>` (ID 16): Natural conversational Vietnamese.
    TuNhien,
    /// `<|style_1|>` (ID 17): Broadcast news / formal / crisp diction.
    TinTuc,
    /// `<|style_2|>` (ID 18): Storytelling / narrative / expressive cadence.
    DocTruyen,
}

impl StyleChoice {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let key = normalize_tag_key(raw);
        match key.as_str() {
            "auto" | "default" | "mac dinh" | "mặc định" => Ok(Self::Auto),
            "tu nhien" | "tự nhiên" | "natural" | "chat" | "conversational" | "hoi thoai"
            | "hội thoại" => Ok(Self::TuNhien),
            "tin tuc" | "tin tức" | "news" | "broadcast" | "formal" | "trang trong"
            | "trang trọng" => Ok(Self::TinTuc),
            "doc truyen" | "đọc truyện" | "ke chuyen" | "kể chuyện" | "story" | "narrative" => {
                Ok(Self::DocTruyen)
            }
            other => Err(format!(
                "`style` không hợp lệ: `{other}` (chọn: auto, tu_nhien, tin_tuc, doc_truyen)."
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::TuNhien => "tu_nhien",
            Self::TinTuc => "tin_tuc",
            Self::DocTruyen => "doc_truyen",
        }
    }

    pub fn weights(self) -> Option<[f32; 3]> {
        // Upstream `v3-Turbo` (`update/`) was fine-tuned with `<|style_0|>` (tu_nhien),
        // so explicit `--style` overrides use a conservative 28% spherical blend to
        // preserve clean frame-0 consonant onsets.
        match self {
            Self::Auto => None,
            Self::TuNhien => Some([1.0, 0.0, 0.0]),
            Self::TinTuc => Some([0.72, 0.28, 0.0]),
            Self::DocTruyen => Some([0.72, 0.0, 0.28]),
        }
    }

    pub fn from_voice_label(_label: Option<&str>) -> [f32; 3] {
        [1.0, 0.0, 0.0]
    }
}

impl<'de> Deserialize<'de> for StyleChoice {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpanEmotion {
    #[default]
    Neutral,
    Happy,
    Sad,
    Whisper,
    Story,
    Serious,
    Urgent,
    Angry,
    Horror,
}

impl SpanEmotion {
    pub fn parse(raw: &str) -> Result<Self, String> {
        parse_span_emotion_key(&normalize_tag_key(raw)).ok_or_else(|| {
            format!(
                "`emotion` không hợp lệ: `{raw}` (chọn: neutral, happy/vui, sad/buon, whisper/thi_tham, story/ke_chuyen, horror/kinh_di, serious/trang_trong, urgent/gap_gap, angry/gian)."
            )
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Happy => "happy",
            Self::Sad => "sad",
            Self::Whisper => "whisper",
            Self::Story => "story",
            Self::Serious => "serious",
            Self::Urgent => "urgent",
            Self::Angry => "angry",
            Self::Horror => "horror",
        }
    }
}

impl<'de> Deserialize<'de> for SpanEmotion {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcousticProfile {
    #[default]
    Neutral,
    HappyBright,
    StoryWarm,
    SadWarm,
    WhisperSoft,
    UrgentCrisp,
    AsideSoft,
    HorrorDark,
}

impl AcousticProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::HappyBright => "bright",
            Self::StoryWarm => "story_warm",
            Self::SadWarm => "warm",
            Self::WhisperSoft => "whisper",
            Self::UrgentCrisp => "crisp",
            Self::AsideSoft => "aside",
            Self::HorrorDark => "horror_dark",
        }
    }
}

/// One planned chunk emitted by the context-to-prosody director.
#[derive(Debug, Clone)]
pub struct ProsodyChunk {
    /// Normalized Vietnamese text (preserving `<|emotion_1..3|>`) ready for
    /// `phonemize_text_with_emotions`.
    pub text: String,
    /// Convex weights `[tu_nhien, tin_tuc, doc_truyen]` for L2-normalized style
    /// vector blending on `v3-Turbo`.
    pub style_weights: [f32; 3],
    /// Additive delta applied on top of the user's base `temperature`.
    pub temp_delta: f32,
    /// Speaking-rate multiplier applied via WSOLA on top of the user's `--speed` (kept at `1.0`).
    pub tempo_mul: f32,
    /// Pure bandlimited windowed-sinc varispeed (`< 1.0` lowers pitch + deepens chest + slows
    /// pace naturally with zero WSOLA double-voice; `> 1.0` lifts pitch + brightens pace).
    pub varispeed: f32,
    /// Acoustic contour applied after decoding (Neutral = transparent Clean-Voice de-harsh).
    pub acoustic: AcousticProfile,
    /// Contextual silence duration (seconds, before user `--speed` scaling) to
    /// insert AFTER this chunk before the next chunk.
    pub post_gap_secs: f64,
    /// Human-readable diagnostic tag (printed by `vieneu g2p`).
    pub context_label: &'static str,
    pub emotion: SpanEmotion,
}

// ============================================================================
// 2. Whitelist Tag Lexicon (Inline Neural, Conversational, Pause & Span)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
enum TagAction {
    NeuralToken(&'static str),
    SpokenCue {
        text: &'static str,
        force_acoustic: Option<AcousticProfile>,
        switch_span: Option<SpanEmotion>,
    },
    ExplicitPause(f64),
    Span(SpanEmotion),
}

fn normalize_tag_key(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .replace(['_', '-'], " ")
        .to_lowercase();
    while s.contains("  ") {
        s = s.replace("  ", " ");
    }
    s.trim().to_string()
}

fn parse_span_emotion_key(key: &str) -> Option<SpanEmotion> {
    match key {
        "bình thường" | "binh thuong" | "tự nhiên" | "tu nhien" | "neutral" | "normal"
        | "reset" | "/" | "/emotion" | "/cam xuc" | "/cảm xúc" => Some(SpanEmotion::Neutral),
        "vui" | "vui vẻ" | "vui ve" | "hào hứng" | "hao hung" | "phấn khích" | "phan khich"
        | "hạnh phúc" | "hanh phuc" | "happy" | "excited" | "cheerful" | "joy" => {
            Some(SpanEmotion::Happy)
        }
        "buồn" | "buon" | "trầm lắng" | "tram lang" | "u sầu" | "u sau" | "nghẹn ngào"
        | "nghen ngao" | "buồn bã" | "buon ba" | "nức nở" | "nuc no" | "khóc" | "khoc"
        | "sob" | "sad" | "melancholy" | "sorrow" | "soft sad" => {
            Some(SpanEmotion::Sad)
        }
        "thì thầm" | "thi tham" | "nói khẽ" | "noi khe" | "khẽ" | "khe" | "thỏ thẻ" | "tho the"
        | "whisper" | "soft" | "murmur" | "quiet" => Some(SpanEmotion::Whisper),
        "kể chuyện" | "ke chuyen" | "tự sự" | "tu su" | "sâu lắng" | "sau lang" | "đọc truyện"
        | "doc truyen" | "story" | "narrative" | "calm" => Some(SpanEmotion::Story),
        "trang trọng" | "trang trong" | "tin tức" | "tin tuc" | "nghiêm túc" | "nghiem tuc"
        | "chính luận" | "chinh luan" | "news" | "serious" | "formal" => Some(SpanEmotion::Serious),
        "gấp gáp" | "gap gap" | "căng thẳng" | "cang thang" | "khẩn cấp" | "khan cap"
        | "quyết liệt" | "quyet liet" | "urgent" | "tense" | "intense" => {
            Some(SpanEmotion::Urgent)
        }
        "giận" | "gian" | "tức giận" | "tuc gian" | "giận dữ" | "gian du" | "bực tức"
        | "buc tuc" | "angry" | "furious" => Some(SpanEmotion::Angry),
        "kinh dị" | "kinh di" | "ma mị" | "ma mi" | "rùng rợn" | "rung ron" | "u ám" | "u am"
        | "bí ẩn" | "bi an" | "đáng sợ" | "dang so" | "truyện ma" | "truyen ma" | "horror"
        | "spooky" | "eerie" | "creepy" => Some(SpanEmotion::Horror),
        _ => None,
    }
}

/// Maps an inline neural paralinguistic tag (`[cười]`, `[khúc khích]`, `[haizz]`,
/// `<|emotion_1|>`, ...) to its trained `<|emotion_1..3|>` token if recognized.
pub fn neural_emotion_token(tag: &str) -> Option<String> {
    let t = tag.trim();
    if t.starts_with("<|emotion_") && t.ends_with("|>") {
        return Some(t.to_string());
    }
    if !(t.starts_with('[') && t.ends_with(']') && t.len() >= 2) {
        return None;
    }
    let key = normalize_tag_key(t);
    let k = match key.as_str() {
        "cười" | "cuoi" | "cười nhẹ" | "cuoi nhe" | "khúc khích" | "khuc khich" | "cười khẽ"
        | "cuoi khe" | "cười lạnh" | "cuoi lanh" | "cười gằn" | "cuoi gan" | "cười ma mị"
        | "cuoi ma mi" | "cười khẩy" | "cuoi khay" | "haha" | "hehe" | "hihi" | "laugh"
        | "chuckle" | "giggle" => 1,
        "thở dài" | "tho dai" | "thở phào" | "tho phao" | "thở lạnh" | "tho lanh"
        | "rùng mình" | "rung minh" | "haizz" | "haiz" | "sigh" | "exhale" => 2,
        "hắng giọng" | "hang giong" | "e hèm" | "e hem" | "khụ" | "khu" | "ho nhẹ" | "ho nhe"
        | "clear throat" | "ahem" | "cough" => 3,
        _ => return None,
    };
    Some(format!("<|emotion_{k}|>"))
}

fn parse_pause_tag(key: &str) -> Option<f64> {
    let rest = if let Some(r) = key.strip_prefix("nghỉ") {
        r
    } else if let Some(r) = key.strip_prefix("nghi") {
        r
    } else if let Some(r) = key.strip_prefix("pause") {
        r
    } else if let Some(r) = key.strip_prefix("break") {
        r
    } else {
        return None;
    };
    let rest = rest.trim_start_matches([':', '=', ' ']).trim();
    if rest.is_empty() {
        return Some(0.45);
    }
    if let Some(ms_str) = rest.strip_suffix("ms") {
        let ms: f64 = ms_str.trim().replace(',', ".").parse().ok()?;
        return Some((ms / 1000.0).clamp(0.05, 5.0));
    }
    let sec_str = rest
        .strip_suffix('s')
        .or_else(|| rest.strip_suffix("giây"))
        .or_else(|| rest.strip_suffix("giay"))
        .unwrap_or(rest);
    let secs: f64 = sec_str.trim().replace(',', ".").parse().ok()?;
    Some(secs.clamp(0.05, 5.0))
}

fn classify_tag(raw_tag: &str) -> Option<TagAction> {
    let t = raw_tag.trim();
    if t.starts_with("<|emotion_") && t.ends_with("|>") {
        return match t {
            "<|emotion_1|>" => Some(TagAction::NeuralToken("<|emotion_1|>")),
            "<|emotion_2|>" => Some(TagAction::NeuralToken("<|emotion_2|>")),
            "<|emotion_3|>" => Some(TagAction::NeuralToken("<|emotion_3|>")),
            _ => None,
        };
    }
    if !(t.starts_with('[') && t.ends_with(']') && t.len() >= 2) {
        return None;
    }
    let key = normalize_tag_key(t);
    if key.is_empty() {
        return None;
    }

    // 1. Trained neural events `<|emotion_1..3|>`
    if let Some(tok) = neural_emotion_token(t) {
        let static_tok = match tok.as_str() {
            "<|emotion_1|>" => "<|emotion_1|>",
            "<|emotion_2|>" => "<|emotion_2|>",
            "<|emotion_3|>" => "<|emotion_3|>",
            _ => return None,
        };
        return Some(TagAction::NeuralToken(static_tok));
    }

    // 2. Explicit pause tags (`[nghỉ 0.8s]`, `[pause:500ms]`, ...)
    if let Some(secs) = parse_pause_tag(&key) {
        return Some(TagAction::ExplicitPause(secs));
    }

    // 3. Spoken Vietnamese conversational cues (rendered naturally in-voice)
    match key.as_str() {
        "ừm" | "um" | "umm" | "ngập ngừng" | "ngap ngung" | "uh" => {
            return Some(TagAction::SpokenCue {
                text: "ừm,",
                force_acoustic: None,
                switch_span: None,
            });
        }
        "ờ" | "ờm" | "om" | "hmm" | "hm" | "suy nghĩ" | "suy nghi" => {
            return Some(TagAction::SpokenCue {
                text: "ờm,",
                force_acoustic: None,
                switch_span: None,
            });
        }
        "ồ" | "ooh" | "wow" | "ngạc nhiên" | "ngac nhien" => {
            return Some(TagAction::SpokenCue {
                text: "ồ!",
                force_acoustic: None,
                switch_span: None,
            });
        }
        "á" | "giật mình" | "giat minh" | "gasp" => {
            return Some(TagAction::SpokenCue {
                text: "á!",
                force_acoustic: None,
                switch_span: None,
            });
        }
        "suỵt" | "suyt" | "shh" | "shhh" => {
            return Some(TagAction::SpokenCue {
                text: "suỵt,",
                force_acoustic: Some(AcousticProfile::WhisperSoft),
                switch_span: None,
            });
        }
        _ => {}
    }

    // 4. Span emotion states (`[vui]`, `[buồn]`, `[thì thầm]`, ...)
    if let Some(span) = parse_span_emotion_key(&key) {
        return Some(TagAction::Span(span));
    }

    // Unrecognized brackets (e.g. `[1]`, `[TP.HCM]`) are kept verbatim for G2P!
    None
}

// ============================================================================
// 3. Context Detection & 8-Level Pause Topology
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextKind {
    Neutral,
    Dialogue,
    Reflective,
    DataNews,
    Exclaim,
    Question,
    Aside,
    Horror,
}

impl ContextKind {
    fn label(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Dialogue => "dialogue",
            Self::Reflective => "story",
            Self::DataNews => "news",
            Self::Exclaim => "exclaim",
            Self::Question => "question",
            Self::Aside => "aside",
            Self::Horror => "horror",
        }
    }

    /// Coarse grouping used to decide whether adjacent sentences may be packed
    /// into a single chunk without blurring emotional contrast.
    fn pack_group(self) -> u8 {
        match self {
            Self::Neutral => 0,
            Self::Dialogue => 1,
            Self::Reflective => 2,
            Self::DataNews => 3,
            Self::Exclaim => 4,
            Self::Question => 5,
            Self::Aside => 6,
            Self::Horror => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawBoundary {
    Comma,
    Clause,
    Exclaim,
    Sentence,
    Question,
    DialogueTurn,
    Ellipsis,
    Paragraph,
}

impl RawBoundary {
    fn base_seconds(self, expressive: bool) -> f64 {
        let base = match self {
            Self::Comma => 0.22,
            Self::Clause => 0.36,
            Self::Exclaim => 0.38,
            Self::Sentence => 0.48,
            Self::Question => 0.54,
            Self::DialogueTurn => 0.58,
            Self::Ellipsis => 0.65,
            Self::Paragraph => 0.78,
        };
        if expressive {
            match self {
                Self::Ellipsis | Self::Paragraph | Self::DialogueTurn => base * 1.12,
                Self::Exclaim => base * 0.90,
                _ => base,
            }
        } else {
            base
        }
    }
}

fn has_trailing_ellipsis(raw: &str) -> bool {
    let trimmed = raw
        .trim_end()
        .trim_end_matches(|c| matches!(c, '"' | '\'' | '”' | '’' | ')' | '»'));
    trimmed.ends_with('…') || trimmed.ends_with("...") || trimmed.ends_with("..")
}

/// `true` when `marker` occurs in `low` as whole words: a marker edge that is a letter or
/// digit must not touch another letter or digit, so `ủa` does not match inside `của`.
fn contains_marker(low: &str, marker: &str) -> bool {
    let starts_word = marker.chars().next().is_some_and(char::is_alphanumeric);
    let ends_word = marker.chars().next_back().is_some_and(char::is_alphanumeric);
    let mut from = 0usize;
    while let Some(pos) = low[from..].find(marker) {
        let start = from + pos;
        let end = start + marker.len();
        let before_ok =
            !starts_word || !low[..start].chars().next_back().is_some_and(char::is_alphanumeric);
        let after_ok =
            !ends_word || !low[end..].chars().next().is_some_and(char::is_alphanumeric);
        if before_ok && after_ok {
            return true;
        }
        from = start + low[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Longest quoted phrase (in words) still treated as a quoted *term* rather than speech.
const QUOTED_TERM_MAX_WORDS: usize = 6;

/// True when a quoted span reads as a term dropped into a clause (`thị trường "đóng băng"`,
/// `chương trình “Vì ai đó cần bạn”`) rather than something a person says: it is short, has no
/// sentence punctuation of its own, and follows a word directly instead of a speech lead-in
/// such as `nói:` or a comma.
fn is_quoted_term(before: &str, inner: &str) -> bool {
    let inner = inner.trim();
    let Some(last) = inner.chars().next_back() else {
        return true;
    };
    if matches!(last, '.' | ',' | '!' | '?' | '…') || inner.split_whitespace().count() > QUOTED_TERM_MAX_WORDS {
        return false;
    }
    before.trim_end().chars().next_back().is_some_and(char::is_alphanumeric)
}

/// True when the sentence carries quoted speech: an opening quote that is still open at the end
/// of the sentence, or a closed `“…”` / `"…"` span that is not just a quoted term.
fn has_spoken_quote(t: &str) -> bool {
    let mut rest = t;
    let mut consumed = 0usize;
    loop {
        let Some(open_rel) = rest.find(['“', '"']) else {
            return false;
        };
        let open_ch = rest[open_rel..].chars().next().unwrap_or('"');
        let close_ch = if open_ch == '“' { '”' } else { '"' };
        let inner_start = open_rel + open_ch.len_utf8();
        let Some(close_rel) = rest[inner_start..].find(close_ch) else {
            // Unclosed: a curly opener always starts speech that runs past this sentence; a lone
            // straight quote only counts at the very start (`"Đi thôi.`), as before.
            return open_ch == '“' || consumed + open_rel == 0;
        };
        let inner = &rest[inner_start..inner_start + close_rel];
        if !is_quoted_term(&t[..consumed + open_rel], inner) {
            return true;
        }
        let next = inner_start + close_rel + close_ch.len_utf8();
        consumed += next;
        rest = &rest[next..];
    }
}

fn is_dialogue_sentence(raw: &str) -> bool {
    let t = raw.trim();
    if t.starts_with('—') || t.starts_with('–') || t.starts_with("- ") || has_spoken_quote(t) {
        return true;
    }
    let low = t.to_lowercase();
    // `này,` only calls someone at the start of a sentence (`Này, lấy giùm tôi ly nước.`);
    // anywhere else it is the demonstrative (`trong trường hợp này, …`).
    if low.starts_with("này,") {
        return true;
    }
    const DIALOGUE_MARKERS: &[&str] = &[
        "trời ơi",
        "ôi trời",
        "ủa",
        "hả?",
        "sao thế",
        "sao vậy",
        "nhé",
        "nhỉ",
        "cơ mà",
        "thôi nào",
        "nghe này",
        "anh ơi",
        "em ơi",
        "bạn ơi",
        "mẹ ơi",
        "bố ơi",
        "con ơi",
        "thật á",
        "thật sao",
    ];
    DIALOGUE_MARKERS.iter().any(|m| contains_marker(&low, m))
}

fn is_data_news_sentence(raw: &str) -> bool {
    let low = raw.to_lowercase();
    let digit_groups = raw
        .split(|c: char| !c.is_ascii_digit())
        .filter(|g| !g.is_empty())
        .count();
    let has_unit = raw.contains('%')
        || low.contains("tỷ đồng")
        || low.contains("triệu đồng")
        || low.contains("usd")
        || low.contains("km/h")
        || low.contains("mhz")
        || low.contains("khz");
    if digit_groups >= 2 || (digit_groups >= 1 && has_unit) {
        return true;
    }
    const NEWS_MARKERS: &[&str] = &[
        "theo báo cáo",
        "theo thống kê",
        "tổng cộng",
        "tỷ lệ",
        "tăng trưởng",
        "quy định",
        "thông báo",
        "ghi nhận",
        "dự báo",
        "chỉ số",
        "bản tin",
        "cụ thể là",
        "lưu ý rằng",
    ];
    NEWS_MARKERS.iter().any(|m| contains_marker(&low, m))
}

/// Longest sentence (in words) whose trailing `…` is read as a thought trailing off. Longer
/// ones are almost always lists ending in "and so on" (`nông sản, lâm sản, khoáng sản...`).
const TRAILING_OFF_MAX_WORDS: usize = 12;

/// A trailing ellipsis that marks hesitation or a thought left hanging, not the end of a list.
fn is_trailing_off(raw: &str) -> bool {
    has_trailing_ellipsis(raw) && raw.split_whitespace().count() <= TRAILING_OFF_MAX_WORDS
}

fn is_reflective_story_sentence(raw: &str) -> bool {
    if is_trailing_off(raw) {
        return true;
    }
    let low = raw.to_lowercase();
    const STORY_MARKERS: &[&str] = &[
        "chiều mưa",
        "đêm mưa",
        "màn đêm",
        "lặng lẽ",
        "im lặng",
        "cô đơn",
        "nỗi buồn",
        "ngày xưa",
        "năm ấy",
        "hôm ấy",
        "chợt nhận ra",
        "xa xăm",
        "hoài niệm",
        "tiếc nuối",
        "nghẹn ngào",
        "lặng người",
        "thì thầm",
        "từ thuở",
        "gió lạnh",
        "mưa rơi",
        "ánh đèn",
        "ký ức",
        "lòng chùng xuống",
    ];
    STORY_MARKERS.iter().any(|m| contains_marker(&low, m))
}

fn is_horror_sentence(raw: &str) -> bool {
    let low = raw.to_lowercase();
    const HORROR_MARKERS: &[&str] = &[
        "bóng đen",
        "bóng tối lạnh",
        "tiếng bước chân",
        "nghĩa địa",
        "ma ám",
        "hồn ma",
        "xác chết",
        "lạnh sống lưng",
        "tiếng cào",
        "căn nhà hoang",
        "đứng sau lưng",
        "sát sau lưng",
        "sau gáy",
        "khóc thầm",
        "máu chảy",
    ];
    HORROR_MARKERS.iter().any(|m| contains_marker(&low, m))
}

fn is_parenthetical_aside(raw: &str) -> bool {
    let t = raw.trim();
    t.starts_with('(') && t.ends_with(')') && t.len() >= 4
}

/// Classifies one raw sentence. `allow_horror` gates the keyword-triggered horror context:
/// phrases such as `sau gáy` or `máu chảy` also occur in ordinary medical or news prose, so
/// they only darken the voice when the caller has a reason to expect a horror story
/// (`--prosody expressive`, or an explicit `[kinh dị]` tag / `--emotion kinh_di` earlier in
/// the same text).
fn classify_sentence_context(raw: &str, allow_horror: bool) -> ContextKind {
    if is_parenthetical_aside(raw) {
        return ContextKind::Aside;
    }
    let trimmed = raw
        .trim_end()
        .trim_end_matches(|c| matches!(c, '"' | '\'' | '”' | '’' | ')' | '»'));
    let ends_q = trimmed.ends_with('?');
    let ends_e = trimmed.ends_with('!');
    let is_ellipsis = is_trailing_off(raw);

    if is_data_news_sentence(raw) && !ends_e {
        return ContextKind::DataNews;
    }
    if allow_horror && is_horror_sentence(raw) {
        return ContextKind::Horror;
    }
    if is_reflective_story_sentence(raw) && !ends_e && !ends_q {
        return ContextKind::Reflective;
    }
    if ends_e {
        return ContextKind::Exclaim;
    }
    if ends_q {
        return ContextKind::Question;
    }
    if is_dialogue_sentence(raw) {
        return ContextKind::Dialogue;
    }
    if is_ellipsis {
        return ContextKind::Reflective;
    }
    ContextKind::Neutral
}

/// How many sentences an opening `“` may stay open before it is treated as a stray mark.
const MAX_QUOTE_CARRY_SENTENCES: usize = 6;

/// Marks the sentences that start inside a `“…”` quote opened by an earlier sentence of the
/// same run. The sentence splitter keeps a balanced quote in one piece, so this only matters
/// when a paragraph's quotes do not balance and it falls back to splitting at every full stop:
/// without it the second sentence of a spoken line reads as narration and gets a turn pause.
fn sentences_inside_open_quote(sents: &[String]) -> Vec<bool> {
    let mut inside = vec![false; sents.len()];
    let mut open = 0usize;
    let mut carried = 0usize;
    for (i, sent) in sents.iter().enumerate() {
        if open > 0 {
            if carried < MAX_QUOTE_CARRY_SENTENCES {
                inside[i] = true;
                carried += 1;
            } else {
                open = 0;
            }
        }
        open = (open + sent.matches('“').count()).saturating_sub(sent.matches('”').count());
        if open == 0 {
            carried = 0;
        }
    }
    inside
}

fn classify_raw_boundary(raw: &str, cur_diag: bool, next_diag: Option<bool>) -> RawBoundary {
    if has_trailing_ellipsis(raw) {
        return RawBoundary::Ellipsis;
    }
    let trimmed = raw
        .trim_end()
        .trim_end_matches(|c| matches!(c, '"' | '\'' | '”' | '’' | ')' | '»'));
    if next_diag.is_some_and(|next| next != cur_diag) {
        return RawBoundary::DialogueTurn;
    }
    match trimmed.chars().last() {
        Some('?') => RawBoundary::Question,
        Some('!') => RawBoundary::Exclaim,
        Some('.') => RawBoundary::Sentence,
        Some(';' | ':' | '—' | '–') => RawBoundary::Clause,
        Some(',') => RawBoundary::Comma,
        _ => RawBoundary::Sentence,
    }
}

#[derive(Debug, Clone)]
struct SpanRun {
    raw_text: String,
    span_emotion: SpanEmotion,
    forced_acoustic: Option<AcousticProfile>,
    explicit_pause_after: Option<f64>,
    /// An explicit reset tag (`[/emotion]`, `[bình thường]`) stands right before this run.
    after_reset: bool,
}

/// Splits a paragraph at its tags. The second value is the last `[kinh dị]` or reset tag when
/// no text follows it in this paragraph (a tag on a line of its own), so that it still arms
/// or disarms keyword horror for the paragraphs that follow.
fn split_paragraph_by_tags(para: &str, initial_emotion: SpanEmotion) -> (Vec<SpanRun>, Option<SpanEmotion>) {
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    let re = TAG_RE.get_or_init(|| Regex::new(r"\\?\[[^\]]+\]|<\|emotion_\d+\|>").unwrap());

    let mut runs: Vec<SpanRun> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_emotion = initial_emotion;
    let mut cur_forced_acoustic: Option<AcousticProfile> = None;

    let flush = |runs: &mut Vec<SpanRun>,
                 cur_text: &mut String,
                 cur_emotion: SpanEmotion,
                 cur_forced_acoustic: &mut Option<AcousticProfile>,
                 pause_after: Option<f64>| {
        let trimmed = cur_text.trim();
        if !trimmed.is_empty() {
            runs.push(SpanRun {
                raw_text: trimmed.to_string(),
                span_emotion: cur_emotion,
                forced_acoustic: cur_forced_acoustic.take(),
                explicit_pause_after: pause_after,
                after_reset: false,
            });
            cur_text.clear();
        } else if let Some(p) = pause_after {
            if let Some(last) = runs.last_mut() {
                last.explicit_pause_after = Some(last.explicit_pause_after.unwrap_or(0.0) + p);
            }
        }
    };

    // Horror and reset tags with `runs.len()` at that point = index of the run that follows.
    let mut marks: Vec<(usize, SpanEmotion)> = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(para) {
        let before = &para[last..m.start()];
        let tag_str = m.as_str();
        // `\[tin tức]` is an escaped bracket: read its text aloud instead of treating it as a tag.
        if let Some(literal) = tag_str.strip_prefix('\\') {
            cur_text.push_str(before);
            cur_text.push_str(literal);
            last = m.end();
            continue;
        }
        match classify_tag(tag_str) {
            None => {
                // Unknown bracket like `[1]` — keep verbatim
                cur_text.push_str(before);
                cur_text.push_str(tag_str);
            }
            Some(TagAction::NeuralToken(tok)) => {
                cur_text.push_str(before);
                if !cur_text.is_empty() && !cur_text.ends_with(char::is_whitespace) {
                    cur_text.push(' ');
                }
                cur_text.push_str(tok);
                // Match training corpus punctuation (`<|emotion_1..3|>, ...`) when a laugh,
                // sigh, or throat-clear precedes spoken words with no punctuation, preventing
                // the cue from co-articulating into the next syllable's initial consonant.
                if matches!(tok, "<|emotion_1|>" | "<|emotion_2|>" | "<|emotion_3|>") {
                    if let Some(next_ch) = para[m.end()..].trim_start().chars().next() {
                        if !matches!(next_ch, '.' | ',' | '!' | '?' | ';' | ':' | '…' | '[') {
                            cur_text.push(',');
                        }
                    }
                }
                cur_text.push(' ');
            }
            Some(TagAction::SpokenCue {
                text,
                force_acoustic,
                switch_span,
            }) => {
                cur_text.push_str(before);
                if let Some(new_span) = switch_span {
                    if !cur_text.trim().is_empty() && new_span != cur_emotion {
                        flush(
                            &mut runs,
                            &mut cur_text,
                            cur_emotion,
                            &mut cur_forced_acoustic,
                            None,
                        );
                    }
                    cur_emotion = new_span;
                }
                if force_acoustic.is_some() && cur_forced_acoustic.is_none() {
                    if !cur_text.trim().is_empty() && cur_emotion == SpanEmotion::Neutral {
                        flush(
                            &mut runs,
                            &mut cur_text,
                            cur_emotion,
                            &mut cur_forced_acoustic,
                            None,
                        );
                    }
                    cur_forced_acoustic = force_acoustic;
                }
                if !cur_text.is_empty() && !cur_text.ends_with(char::is_whitespace) {
                    cur_text.push(' ');
                }
                cur_text.push_str(text);
                cur_text.push(' ');
            }
            Some(TagAction::ExplicitPause(secs)) => {
                cur_text.push_str(before);
                flush(
                    &mut runs,
                    &mut cur_text,
                    cur_emotion,
                    &mut cur_forced_acoustic,
                    Some(secs),
                );
            }
            Some(TagAction::Span(new_span)) => {
                cur_text.push_str(before);
                flush(
                    &mut runs,
                    &mut cur_text,
                    cur_emotion,
                    &mut cur_forced_acoustic,
                    None,
                );
                cur_emotion = new_span;
                if matches!(new_span, SpanEmotion::Neutral | SpanEmotion::Horror) {
                    marks.push((runs.len(), new_span));
                }
            }
        }
        last = m.end();
    }
    cur_text.push_str(&para[last..]);
    flush(
        &mut runs,
        &mut cur_text,
        cur_emotion,
        &mut cur_forced_acoustic,
        None,
    );
    let mut trailing = None;
    for (idx, span) in marks {
        match runs.get_mut(idx) {
            // A horror tag followed by text needs no mark: its run is a horror span.
            Some(run) => run.after_reset = span == SpanEmotion::Neutral,
            None => trailing = Some(span),
        }
    }
    (runs, trailing)
}

fn strip_leading_dialogue_marker(raw: &str) -> &str {
    let mut s = raw.trim_start();
    loop {
        if let Some(rest) = s
            .strip_prefix('—')
            .or_else(|| s.strip_prefix('–'))
            .or_else(|| s.strip_prefix('•'))
            .or_else(|| s.strip_prefix("- "))
        {
            s = rest.trim_start();
        } else {
            break;
        }
    }
    s
}

/// Normalizes a sentence that may contain `<|emotion_1..3|>` tokens while preserving
/// punctuation attached right after an emotion token (`<|emotion_2|>, ...`) and avoiding
/// redundant double periods right after trailing emotion tokens (`"đi. <|emotion_2|>."`).
fn normalize_chunk_preserving_tokens(g2p: &SeaG2pPipeline, raw: &str) -> String {
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOK_RE.get_or_init(|| Regex::new(r"<\|emotion_\d+\|>").unwrap());

    if !raw.contains("<|emotion_") {
        return apply_punc_norm(&g2p.normalize(raw, false));
    }

    let mut parts: Vec<String> = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(raw) {
        if m.start() < last {
            continue;
        }
        let seg = raw[last..m.start()].trim();
        if !seg.is_empty() {
            let n = g2p.normalize(seg, false);
            if !n.is_empty() {
                parts.push(n);
            }
        }
        let mut tok = m.as_str().to_string();
        let mut next_pos = m.end();
        for (bi, ch) in raw[m.end()..].char_indices() {
            if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':') {
                tok.push(ch);
                next_pos = m.end() + bi + ch.len_utf8();
            } else {
                break;
            }
        }
        parts.push(tok);
        last = next_pos;
    }
    let tail = raw[last..].trim();
    if !tail.is_empty() {
        let n = g2p.normalize(tail, false);
        if !n.is_empty() {
            parts.push(n);
        }
    }
    let joined = parts.join(" ");
    let trimmed = joined.trim();
    if trimmed.ends_with("|>") {
        trimmed.to_string()
    } else {
        apply_punc_norm(trimmed)
    }
}

fn effective_readable_chars(s: &str) -> usize {
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOK_RE.get_or_init(|| Regex::new(r"<\|emotion_\d+\|>").unwrap());
    re.replace_all(s, "")
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
        .chars()
        .count()
}

/// Splits a long horror sentence (`>= 52` readable chars) at internal clause/ellipsis
/// boundaries (`…`, `...`, `;`, `:`, `—`, `–`, `,`) ONLY when both sides have `>= 24`
/// readable characters, preserving full AR stability while building eerie suspense pauses.
fn split_horror_clauses(sent: &str) -> Vec<(String, bool)> {
    let trimmed = sent.trim();
    if effective_readable_chars(trimmed) < 52 {
        return vec![(trimmed.to_string(), false)];
    }
    let bytes = trimmed.as_bytes();
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut seg_start = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        let ch = trimmed[idx..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        let (is_delim, is_ellipsis, end_byte) = if ch == '…' {
            (true, true, idx + ch_len)
        } else if ch == '.' && trimmed[idx..].starts_with("..") {
            let mut e = idx;
            while e < bytes.len() && bytes[e] == b'.' {
                e += 1;
            }
            (true, true, e)
        } else if matches!(ch, ';' | ':' | '—' | '–' | ',') {
            (true, false, idx + ch_len)
        } else {
            (false, false, idx + ch_len)
        };
        if is_delim {
            let left = trimmed[seg_start..end_byte].trim();
            let right = trimmed[end_byte..].trim();
            if effective_readable_chars(left) >= 24 && effective_readable_chars(right) >= 24 {
                out.push((left.to_string(), is_ellipsis));
                seg_start = end_byte;
            }
        }
        idx = end_byte;
    }
    let tail = trimmed[seg_start..].trim();
    if !tail.is_empty() {
        out.push((tail.to_string(), false));
    }
    if out.is_empty() {
        vec![(trimmed.to_string(), false)]
    } else {
        out
    }
}

/// Returns `(style_weights, temp_delta, varispeed, pause_mul, acoustic, unpack_sentences)`
/// for an explicit span emotion.
///
/// With `steer_emotions` (v3-Turbo) the emotions that have a measured speaker-embedding
/// direction (`crate::emotion_steer`) are voiced by the model itself, so they get no tape
/// speed change and no EQ contour here, only a pause multiplier. Without it (v3-Nano, whose
/// embedding space has no measured directions) they keep the post-processing profile.
fn span_profile(
    span: SpanEmotion,
    expressive: bool,
    steer_emotions: bool,
) -> ([f32; 3], f32, f32, f64, AcousticProfile, bool) {
    let mul = if expressive { 1.20f32 } else { 1.0f32 };
    if steer_emotions && crate::emotion_steer::is_steered(span) {
        let pause_mul = match span {
            SpanEmotion::Urgent => 0.75,
            SpanEmotion::Sad => 1.25,
            _ => 0.90,
        };
        return ([1.0, 0.0, 0.0], 0.0, 1.000, pause_mul, AcousticProfile::Neutral, false);
    }
    // Post-processing profiles: `style_weights = [1.0, 0.0, 0.0]` (`<|style_0|>`), WSOLA
    // `tempo_mul = 1.0`, bandlimited sinc `varispeed` (shifts pitch, formants and pace
    // together), unpacked suspense pauses and an EQ contour.
    match span {
        SpanEmotion::Neutral => ([1.0, 0.0, 0.0], 0.0, 1.000, 1.00, AcousticProfile::Neutral, false),
        SpanEmotion::Happy => (
            [1.0, 0.0, 0.0],
            0.05 * mul,
            1.045,
            0.78,
            AcousticProfile::HappyBright,
            false,
        ),
        SpanEmotion::Urgent | SpanEmotion::Angry => (
            [1.0, 0.0, 0.0],
            0.04 * mul,
            1.065,
            0.62,
            AcousticProfile::UrgentCrisp,
            false,
        ),
        SpanEmotion::Serious => (
            [1.0, 0.0, 0.0],
            -0.08,
            0.985,
            0.92,
            AcousticProfile::Neutral,
            false,
        ),
        SpanEmotion::Story => (
            [1.0, 0.0, 0.0],
            -0.02,
            0.960,
            1.28,
            AcousticProfile::StoryWarm,
            true,
        ),
        SpanEmotion::Sad => (
            [1.0, 0.0, 0.0],
            -0.05,
            0.935,
            1.50,
            AcousticProfile::SadWarm,
            true,
        ),
        SpanEmotion::Whisper => (
            [1.0, 0.0, 0.0],
            -0.06,
            0.945,
            1.30,
            AcousticProfile::WhisperSoft,
            true,
        ),
        SpanEmotion::Horror => (
            [1.0, 0.0, 0.0],
            -0.04,
            0.895,
            1.85,
            AcousticProfile::HorrorDark,
            true,
        ),
    }
}

/// Plans context-aware prosody chunks for `text`.
///
/// `steer_strength` is `Some(emotion_strength)` when the engine voices `vui` / `buồn` / `giận`
/// / `gấp gáp` by steering the speaker embedding (v3-Turbo), and `None` for v3-Nano so those
/// emotions keep their post-processing profile. A strength of 0 (or less) turns the steered
/// emotions off altogether: they are planned as neutral text, so the result is the same as
/// when no emotion was asked for.
pub fn plan_prosody_chunks(
    g2p: &SeaG2pPipeline,
    text: &str,
    max_chars: usize,
    voice_base_style: [f32; 3],
    mode: ProsodyMode,
    style_override: StyleChoice,
    emotion_override: SpanEmotion,
    steer_strength: Option<f32>,
) -> Vec<ProsodyChunk> {
    let steer_emotions = steer_strength.is_some();
    let steering_off = steer_strength.is_some_and(|s| !(s > 0.0));
    let mute = |emotion: SpanEmotion| {
        if steering_off && crate::emotion_steer::is_steered(emotion) {
            SpanEmotion::Neutral
        } else {
            emotion
        }
    };
    let emotion_override = mute(emotion_override);
    if text.trim().is_empty() {
        return Vec::new();
    }

    static NL_RE: OnceLock<Regex> = OnceLock::new();
    let nl_re = NL_RE.get_or_init(|| Regex::new(r"[\r\n]+").unwrap());

    let expressive = mode == ProsodyMode::Expressive;
    let auto_ctx = mode != ProsodyMode::Off;
    let fixed_style = style_override.weights();

    #[derive(Clone)]
    struct RawUnit {
        norm_text: String,
        style_weights: [f32; 3],
        temp_delta: f32,
        tempo_mul: f32,
        varispeed: f32,
        acoustic: AcousticProfile,
        post_gap_secs: f64,
        context_label: &'static str,
        emotion: SpanEmotion,
        pack_group: u8,
        para_idx: usize,
        hard_break_after: bool,
        explicit_pause_after: bool,
    }

    let mut units: Vec<RawUnit> = Vec::new();
    let paragraphs: Vec<&str> = nl_re
        .split(text)
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();

    // A span tag ends with its paragraph, so a horror story tagged `[kinh dị]` once relies on
    // the horror keywords to stay dark in the paragraphs that follow. Untagged text in `auto`
    // never arms this, which keeps ordinary prose from being read as a ghost story.
    // An explicit `[/emotion]` / `[bình thường]` ends the horror story again.
    let horror_default = expressive || emotion_override == SpanEmotion::Horror;
    let mut horror_armed = horror_default;
    // Tag standing alone at the end of the previous paragraph.
    let mut carried_tag: Option<SpanEmotion> = None;

    for (pi, para) in paragraphs.iter().enumerate() {
        let is_last_para = pi + 1 == paragraphs.len();
        let (mut runs, trailing_tag) = split_paragraph_by_tags(para, emotion_override);
        match carried_tag.take() {
            Some(SpanEmotion::Horror) => horror_armed = true,
            Some(_) => horror_armed = horror_default,
            None => {}
        }
        carried_tag = trailing_tag;
        for run in &mut runs {
            run.span_emotion = mute(run.span_emotion);
        }

        for (ri, run) in runs.iter().enumerate() {
            let is_last_run = ri + 1 == runs.len();
            if run.after_reset {
                horror_armed = horror_default;
            }
            if run.span_emotion == SpanEmotion::Horror {
                horror_armed = true;
            }
            let sents = split_into_sentences(&run.raw_text);
            if sents.is_empty() {
                continue;
            }

            let in_open_quote = if auto_ctx {
                sentences_inside_open_quote(&sents)
            } else {
                Vec::new()
            };
            let spoken = |i: usize| in_open_quote[i] || is_dialogue_sentence(&sents[i]);

            for (si, raw_sent) in sents.iter().enumerate() {
                let is_last_sent = si + 1 == sents.len();

                let ctx = if auto_ctx {
                    match classify_sentence_context(raw_sent, horror_armed) {
                        ContextKind::Neutral if in_open_quote[si] => ContextKind::Dialogue,
                        other => other,
                    }
                } else {
                    ContextKind::Neutral
                };

                // Base style, sampling, sinc varispeed, pause multiplier, acoustic contour & unpack flag.
                let (
                    mut style_w,
                    mut temp_delta,
                    varispeed,
                    pause_mul,
                    mut acoustic,
                    ctx_lbl,
                    unpack_sentences,
                ) = if run.span_emotion != SpanEmotion::Neutral {
                    let (sw, td, vs, pm, ac, unp) = span_profile(run.span_emotion, expressive, steer_emotions);
                    (sw, td, vs, pm, ac, run.span_emotion.as_str(), unp)
                } else if auto_ctx {
                    match ctx {
                        ContextKind::Horror => (
                            voice_base_style,
                            -0.04,
                            if expressive { 0.900 } else { 0.935 },
                            if expressive { 1.75 } else { 1.45 },
                            AcousticProfile::HorrorDark,
                            ctx.label(),
                            true,
                        ),
                        ContextKind::Dialogue => (
                            voice_base_style,
                            if expressive { 0.03 } else { 0.01 },
                            1.000,
                            0.94,
                            AcousticProfile::Neutral,
                            ctx.label(),
                            false,
                        ),
                        ContextKind::DataNews => (
                            voice_base_style,
                            -0.08,
                            0.990,
                            0.94,
                            AcousticProfile::Neutral,
                            ctx.label(),
                            false,
                        ),
                        ContextKind::Reflective => (
                            voice_base_style,
                            -0.03,
                            if expressive { 0.965 } else { 0.985 },
                            if expressive { 1.30 } else { 1.15 },
                            if expressive {
                                AcousticProfile::StoryWarm
                            } else {
                                AcousticProfile::Neutral
                            },
                            ctx.label(),
                            expressive,
                        ),
                        ContextKind::Exclaim => (
                            voice_base_style,
                            if expressive { 0.04 } else { 0.02 },
                            if expressive { 1.030 } else { 1.010 },
                            0.85,
                            if expressive {
                                AcousticProfile::HappyBright
                            } else {
                                AcousticProfile::Neutral
                            },
                            ctx.label(),
                            false,
                        ),
                        ContextKind::Question => (
                            voice_base_style,
                            0.01,
                            1.000,
                            1.04,
                            AcousticProfile::Neutral,
                            ctx.label(),
                            false,
                        ),
                        ContextKind::Aside => (
                            voice_base_style,
                            -0.03,
                            0.975,
                            0.90,
                            AcousticProfile::AsideSoft,
                            ctx.label(),
                            false,
                        ),
                        ContextKind::Neutral => (
                            voice_base_style,
                            0.0,
                            1.000,
                            1.00,
                            AcousticProfile::Neutral,
                            ctx.label(),
                            false,
                        ),
                    }
                } else {
                    (
                        voice_base_style,
                        0.0,
                        1.000,
                        1.00,
                        AcousticProfile::Neutral,
                        "flat",
                        false,
                    )
                };

                // A `[suỵt]` cue colours a neutral run only; a steered emotion keeps its own voice
                // (as the post-processing emotions always did) instead of being muffled whole.
                let steered_run = steer_emotions && crate::emotion_steer::is_steered(run.span_emotion);
                if let Some(forced_ac) = run.forced_acoustic {
                    if acoustic == AcousticProfile::Neutral && !steered_run {
                        acoustic = forced_ac;
                    }
                }
                if let Some(ov) = fixed_style {
                    style_w = ov;
                }

                let raw_bound = if is_last_sent && is_last_run && !is_last_para {
                    RawBoundary::Paragraph
                } else if auto_ctx {
                    classify_raw_boundary(raw_sent, spoken(si), (!is_last_sent).then(|| spoken(si + 1)))
                } else {
                    RawBoundary::Sentence
                };

                let mut sent_gap_secs = if mode == ProsodyMode::Off {
                    if raw_bound == RawBoundary::Paragraph {
                        0.70
                    } else {
                        0.50
                    }
                } else {
                    raw_bound.base_seconds(expressive) * pause_mul
                };
                if run.span_emotion == SpanEmotion::Horror {
                    sent_gap_secs = match raw_bound {
                        RawBoundary::Paragraph => sent_gap_secs.max(1.50),
                        RawBoundary::Ellipsis => sent_gap_secs.max(1.30),
                        RawBoundary::Question | RawBoundary::Exclaim | RawBoundary::DialogueTurn => {
                            sent_gap_secs.max(0.95)
                        }
                        RawBoundary::Sentence => sent_gap_secs.max(0.88),
                        _ => sent_gap_secs.max(0.48),
                    };
                }
                let mut sent_hard_break = unpack_sentences
                    || matches!(
                        raw_bound,
                        RawBoundary::Paragraph | RawBoundary::Ellipsis | RawBoundary::DialogueTurn
                    )
                    || (is_last_sent && !is_last_run);
                let mut sent_explicit_pause = false;

                if is_last_sent {
                    if let Some(exp_pause) = run.explicit_pause_after {
                        sent_gap_secs = exp_pause;
                        sent_hard_break = true;
                        sent_explicit_pause = true;
                    }
                }

                let is_horror = run.span_emotion == SpanEmotion::Horror || ctx == ContextKind::Horror;
                let sub_clauses: Vec<(String, bool)> = if is_horror {
                    split_horror_clauses(raw_sent)
                } else {
                    vec![(raw_sent.clone(), false)]
                };
                let n_sub = sub_clauses.len();
                let clamped_vs = varispeed.clamp(0.82, 1.18);

                for (sci, (sub_raw, sub_is_ellipsis)) in sub_clauses.into_iter().enumerate() {
                    let is_last_sub = sci + 1 == n_sub;
                    let sub_gap = if is_last_sub {
                        sent_gap_secs
                    } else if sub_is_ellipsis {
                        0.88
                    } else {
                        0.48
                    };
                    let sub_hard_break = if is_last_sub { sent_hard_break } else { true };
                    let sub_explicit_pause = if is_last_sub {
                        sent_explicit_pause
                    } else {
                        false
                    };

                    // Strip leading dialogue dashes (`—`, `–`, `- `) before G2P so no stray
                    // leading comma or whitespace artifact pollutes chunk onset.
                    let cleaned_sent = strip_leading_dialogue_marker(&sub_raw);
                    let norm = normalize_chunk_preserving_tokens(g2p, cleaned_sent);
                    if norm.is_empty() {
                        continue;
                    }
                    let pieces = if norm.chars().count() > max_chars {
                        crate::engine::pack_sentences_into_chunks(&[norm], max_chars)
                    } else {
                        vec![norm]
                    };
                    let n_pieces = pieces.len();
                    for (ki, piece) in pieces.into_iter().enumerate() {
                        let is_last_piece = ki + 1 == n_pieces;
                        let p_gap = if is_last_piece {
                            sub_gap
                        } else if mode == ProsodyMode::Off {
                            0.30
                        } else {
                            RawBoundary::Comma.base_seconds(expressive) * pause_mul
                        };
                        temp_delta = temp_delta.clamp(-0.20, 0.12);

                        units.push(RawUnit {
                            norm_text: piece,
                            style_weights: style_w,
                            temp_delta,
                            tempo_mul: 1.0,
                            varispeed: clamped_vs,
                            acoustic,
                            post_gap_secs: p_gap,
                            context_label: ctx_lbl,
                            emotion: run.span_emotion,
                            pack_group: ctx.pack_group(),
                            para_idx: pi,
                            hard_break_after: if is_last_piece { sub_hard_break } else { false },
                            explicit_pause_after: if is_last_piece {
                                sub_explicit_pause
                            } else {
                                false
                            },
                        });
                    }
                }
            }
        }
    }

    if units.is_empty() {
        return Vec::new();
    }

    // Smart prosodic packing: pack adjacent units up to `max_chars` ONLY when
    // they share identical emotion, acoustic contour, varispeed, and compatible context,
    // with no hard pause/ellipsis/dialogue-turn boundary between them.
    let mut packed: Vec<RawUnit> = Vec::with_capacity(units.len());
    for u in units {
        let can_merge = if let Some(prev) = packed.last() {
            !prev.hard_break_after
                && prev.para_idx == u.para_idx
                && prev.emotion == u.emotion
                && prev.acoustic == u.acoustic
                && prev.pack_group == u.pack_group
                && (prev.tempo_mul - u.tempo_mul).abs() < 0.02
                && (prev.varispeed - u.varispeed).abs() < 0.015
                && (prev.norm_text.chars().count() + 1 + u.norm_text.chars().count()) <= max_chars
        } else {
            false
        };
        if can_merge {
            let prev = packed.last_mut().unwrap();
            prev.norm_text.push(' ');
            prev.norm_text.push_str(&u.norm_text);
            prev.post_gap_secs = u.post_gap_secs;
            prev.hard_break_after = u.hard_break_after;
            prev.explicit_pause_after = u.explicit_pause_after;
        } else {
            packed.push(u);
        }
    }

    // Short-chunk AR stability guard (`MIN_PROSODY_CHUNK_CHARS = 24`):
    // Standalone 1-4 word chunks (like `"đi đâu thế?"`) weaken AR conditioning and
    // create cold-start onset boundaries right before dialogue attributions (`"cô khẽ..."`).
    // Merge them with their adjacent neighbor in the same paragraph whenever no explicit
    // `[nghỉ]` break or emotion/acoustic change separates them.
    const MIN_PROSODY_CHUNK_CHARS: usize = 24;
    while packed.len() > 1 {
        let short_idx = packed.iter().enumerate().find_map(|(i, u)| {
            let elen = effective_readable_chars(&u.norm_text);
            if elen > 0 && elen < MIN_PROSODY_CHUNK_CHARS {
                let can_right = i + 1 < packed.len()
                    && !u.explicit_pause_after
                    && u.para_idx == packed[i + 1].para_idx
                    && u.emotion == packed[i + 1].emotion
                    && u.acoustic == packed[i + 1].acoustic
                    && (u.norm_text.chars().count() + 1 + packed[i + 1].norm_text.chars().count())
                        <= max_chars + MIN_PROSODY_CHUNK_CHARS;
                let can_left = i > 0
                    && !packed[i - 1].explicit_pause_after
                    && packed[i - 1].para_idx == u.para_idx
                    && packed[i - 1].emotion == u.emotion
                    && packed[i - 1].acoustic == u.acoustic
                    && (packed[i - 1].norm_text.chars().count() + 1 + u.norm_text.chars().count())
                        <= max_chars + MIN_PROSODY_CHUNK_CHARS;
                if can_right {
                    Some((i, true))
                } else if can_left {
                    Some((i, false))
                } else {
                    None
                }
            } else {
                None
            }
        });
        let Some((i, merge_right)) = short_idx else {
            break;
        };
        if merge_right {
            let next = packed.remove(i + 1);
            packed[i].norm_text.push(' ');
            packed[i].norm_text.push_str(&next.norm_text);
            packed[i].post_gap_secs = next.post_gap_secs;
            packed[i].hard_break_after = next.hard_break_after;
            packed[i].explicit_pause_after = next.explicit_pause_after;
        } else {
            let cur = packed.remove(i);
            packed[i - 1].norm_text.push(' ');
            packed[i - 1].norm_text.push_str(&cur.norm_text);
            packed[i - 1].post_gap_secs = cur.post_gap_secs;
            packed[i - 1].hard_break_after = cur.hard_break_after;
            packed[i - 1].explicit_pause_after = cur.explicit_pause_after;
        }
    }

    // Zero out trailing gap on the final chunk
    if let Some(last) = packed.last_mut() {
        last.post_gap_secs = 0.0;
    }

    packed
        .into_iter()
        .map(|u| ProsodyChunk {
            text: u.norm_text,
            style_weights: u.style_weights,
            temp_delta: u.temp_delta,
            tempo_mul: u.tempo_mul,
            varispeed: u.varispeed,
            acoustic: u.acoustic,
            post_gap_secs: u.post_gap_secs,
            context_label: u.context_label,
            emotion: u.emotion,
        })
        .collect()
}

// ============================================================================
// 4. Artifact-Free Windowed-Sinc Varispeed (Pitch + Formants + Pace Together)
// ============================================================================

/// Returns `true` when `rate` is effectively `1.0` (exact pass-through, zero resampling).
#[inline]
pub fn is_unity_varispeed(rate: f32) -> bool {
    !rate.is_finite() || (rate - 1.0).abs() <= 1e-3
}

/// Streaming & batch-exact 16-tap Blackman-Harris windowed-sinc varispeed resampler.
/// Scales `F0` pitch, vocal-tract resonance, and speaking pace smoothly together (`y[i] = x[i*rate]`)
/// with `< 0.2 ms` lookahead and ZERO glottal splicing or double-voice artifacts.
pub struct VarispeedStream {
    rate: f64,
    cutoff: f64,
    half_support: f64,
    buf: Vec<f32>,
    base_idx: usize,
    out_idx: usize,
    passthrough: bool,
}

impl VarispeedStream {
    pub fn new(rate: f32) -> Self {
        let passthrough = is_unity_varispeed(rate);
        let r = (rate.clamp(0.5, 2.0)) as f64;
        let cutoff = if r > 1.0 {
            (0.94 / r).min(0.95)
        } else {
            0.95
        };
        let half_support = 8.0 / cutoff;
        Self {
            rate: r,
            cutoff,
            half_support,
            buf: Vec::new(),
            base_idx: 0,
            out_idx: 0,
            passthrough,
        }
    }

    #[inline]
    fn eval_at(&self, center: f64, total_in: usize) -> f32 {
        let k_min = (center - self.half_support).ceil().max(0.0) as isize;
        let k_max = ((center + self.half_support).floor() as isize).min((total_in as isize) - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in k_min..=k_max {
            if (k as usize) < self.base_idx {
                continue;
            }
            let x = center - (k as f64);
            let u = x / self.half_support;
            if u.abs() >= 1.0 {
                continue;
            }
            let phase = std::f64::consts::PI * (u + 1.0);
            let win = 0.35875
                - 0.48829 * phase.cos()
                + 0.14128 * (2.0 * phase).cos()
                - 0.01168 * (3.0 * phase).cos();
            let sx = self.cutoff * x;
            let sinc = if sx.abs() < 1e-9 {
                1.0
            } else {
                let p = std::f64::consts::PI * sx;
                p.sin() / p
            };
            let w = sinc * win * self.cutoff;
            acc += (self.buf[(k as usize) - self.base_idx] as f64) * w;
            wsum += w;
        }
        if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        if self.passthrough {
            return samples.to_vec();
        }
        self.buf.extend_from_slice(samples);
        let total_in = self.base_idx + self.buf.len();
        let mut out = Vec::with_capacity(((samples.len() as f64) / self.rate) as usize + 16);
        loop {
            let center = (self.out_idx as f64) * self.rate;
            let need_end = (center + self.half_support).ceil() as usize + 1;
            if need_end >= total_in {
                break;
            }
            out.push(self.eval_at(center, total_in));
            self.out_idx += 1;
        }
        let keep_from = ((self.out_idx as f64) * self.rate - self.half_support)
            .floor()
            .max(0.0) as usize;
        if keep_from > self.base_idx {
            let drop_n = (keep_from - self.base_idx).min(self.buf.len());
            self.buf.drain(..drop_n);
            self.base_idx += drop_n;
        }
        out
    }

    pub fn finish(&mut self) -> Vec<f32> {
        if self.passthrough {
            return Vec::new();
        }
        let total_in = self.base_idx + self.buf.len();
        if total_in == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        loop {
            let center = (self.out_idx as f64) * self.rate;
            if center >= total_in as f64 {
                break;
            }
            out.push(self.eval_at(center, total_in));
            self.out_idx += 1;
        }
        self.buf.clear();
        self.base_idx = total_in;
        out
    }
}

/// Applies pure bandlimited windowed-sinc varispeed to a complete batch chunk
/// (bit-exact match with [`VarispeedStream`]).
pub fn varispeed_sinc(samples: &[f32], rate: f32) -> Vec<f32> {
    if samples.is_empty() || is_unity_varispeed(rate) {
        return samples.to_vec();
    }
    let mut vs = VarispeedStream::new(rate);
    let mut out = vs.push(samples);
    out.extend_from_slice(&vs.finish());
    out
}

// ============================================================================
// 5. Safe Stateful Acoustic Contour Shaper (RBJ 2nd-Order Biquad + Soft Guard)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn high_pass(sr: f32, freq: f32, q: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * (freq / sr).clamp(0.0005, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_shelf(sr: f32, freq: f32, db_gain: f32, q: f32) -> Self {
        let a = 10.0f32.powf(db_gain / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * (freq / sr).clamp(0.0005, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(sr: f32, freq: f32, db_gain: f32, q: f32) -> Self {
        let a = 10.0f32.powf(db_gain / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * (freq / sr).clamp(0.0005, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    // True `-1.0 dBFS` headroom ceiling (`0.82 + 0.07 = 0.89`).
    const KNEE: f32 = 0.82;
    const HEADROOM: f32 = 0.07;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        x.signum() * (KNEE + HEADROOM * ((ax - KNEE) / HEADROOM).tanh())
    }
}

/// 2-tap mutually-prime damped dark room reflection (`89 ms` & `149 ms`, band-limited
/// `190..1750 Hz`) used exclusively by [`AcousticProfile::HorrorDark`] to cast a faint
/// midnight hallway shadow behind speech without muddying diction or echoing sibilants.
struct HorrorEcho {
    buf1: Vec<f32>,
    idx1: usize,
    buf2: Vec<f32>,
    idx2: usize,
    in_hp_prev_x: f32,
    in_hp_prev_y: f32,
    hp_r: f32,
    in_lp: f32,
    in_lp_a: f32,
    fb_lp1: f32,
    fb_lp2: f32,
    fb_lp_a: f32,
}

impl HorrorEcho {
    fn new(srf: f32) -> Self {
        let len1 = ((0.089 * srf) as usize).max(64);
        let len2 = ((0.149 * srf) as usize).max(96);
        let hp_r = (-2.0 * std::f32::consts::PI * 190.0 / srf).exp();
        let in_lp_a = 1.0 - (-2.0 * std::f32::consts::PI * 1750.0 / srf).exp();
        let fb_lp_a = 1.0 - (-2.0 * std::f32::consts::PI * 1500.0 / srf).exp();
        Self {
            buf1: vec![0.0; len1],
            idx1: 0,
            buf2: vec![0.0; len2],
            idx2: 0,
            in_hp_prev_x: 0.0,
            in_hp_prev_y: 0.0,
            hp_r,
            in_lp: 0.0,
            in_lp_a,
            fb_lp1: 0.0,
            fb_lp2: 0.0,
            fb_lp_a,
        }
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let hp = self.hp_r * (self.in_hp_prev_y + x - self.in_hp_prev_x);
        self.in_hp_prev_x = x;
        self.in_hp_prev_y = hp;
        self.in_lp += self.in_lp_a * (hp - self.in_lp);
        let send = self.in_lp;

        let d1 = self.buf1[self.idx1];
        let d2 = self.buf2[self.idx2];
        self.fb_lp1 += self.fb_lp_a * (d2 - self.fb_lp1);
        self.fb_lp2 += self.fb_lp_a * (d1 - self.fb_lp2);
        self.buf1[self.idx1] = send + 0.25 * self.fb_lp1;
        self.buf2[self.idx2] = send + 0.25 * self.fb_lp2;
        self.idx1 = (self.idx1 + 1) % self.buf1.len();
        self.idx2 = (self.idx2 + 1) % self.buf2.len();

        x + 0.095 * 0.5 * (d1 + d2)
    }
}

fn apply_cosine_fade_tail(wav: &mut [f32], fade_samples: usize) {
    let n = fade_samples.min(wav.len());
    if n == 0 {
        return;
    }
    let start = wav.len() - n;
    for i in 0..n {
        let w = 0.5 * (1.0 + (std::f64::consts::PI * (i + 1) as f64 / n as f64).cos());
        wav[start + i] *= w as f32;
    }
}

/// Stateful per-chunk Clean-Voice Dynamic De-Harsh / De-Esser & Acoustic Contour
/// Shaper compatible with both Batch and Streaming.
///
/// Always active (even in `Neutral` / `--prosody off`) to tame upper-mid ear-canal
/// glare (`2.6–5.5 kHz`) and sharp sibilants (`5.5–10 kHz`) on bright voices like
/// `hai_dang` & `truc_ly` while staying algebraically transparent on warm voices
/// (`thien_minh`) whose HF/body ratio stays below threshold.
pub struct AcousticShaper {
    profile: AcousticProfile,
    gain: f32,
    // Always-on studio anti-glare & HF smoothing
    anti_glare: Biquad,
    hf_smooth: Biquad,
    // Zero-phase-error complementary split (`low + hi == x`) dynamic de-harsh/de-esser
    lp_alpha: f32,
    lp1: f32,
    lp2: f32,
    env_att: f32,
    env_rel: f32,
    env_low: f32,
    env_hi: f32,
    // Optional non-harsh emotion contour
    f1: Option<Biquad>,
    f2: Option<Biquad>,
    // Optional dark midnight hallway ambience (HorrorDark only — 0 bytes on other modes)
    horror_echo: Option<Box<HorrorEcho>>,
}

impl AcousticShaper {
    pub fn new(sr: u32, profile: AcousticProfile) -> Self {
        let srf = sr.max(8000) as f32;
        let lp_alpha = 1.0 - (-2.0 * std::f32::consts::PI * 2500.0 / srf).exp();
        let env_att = 1.0 - (-1.0 / (0.0012 * srf)).exp();
        let env_rel = 1.0 - (-1.0 / (0.035 * srf)).exp();
        let anti_glare = Biquad::peaking(srf, 3400.0, -1.5, 0.90);
        let hf_smooth = Biquad::high_shelf(srf, 8500.0, -2.0, 0.707);

        let (gain, f1, f2, horror_echo) = match profile {
            AcousticProfile::Neutral => (1.0, None, None, None),
            AcousticProfile::HappyBright => (
                1.0,
                Some(Biquad::peaking(srf, 240.0, 1.2, 0.80)),
                Some(Biquad::peaking(srf, 1550.0, 1.8, 0.85)),
                None,
            ),
            AcousticProfile::UrgentCrisp => (
                1.0,
                Some(Biquad::high_pass(srf, 95.0, 0.707)),
                Some(Biquad::peaking(srf, 1350.0, 2.0, 0.90)),
                None,
            ),
            AcousticProfile::StoryWarm => (
                1.0,
                Some(Biquad::peaking(srf, 155.0, 1.8, 0.80)),
                Some(Biquad::high_shelf(srf, 2800.0, -1.5, 0.707)),
                None,
            ),
            AcousticProfile::SadWarm => (
                10.0f32.powf(-1.0 / 20.0),
                Some(Biquad::peaking(srf, 150.0, 2.0, 0.80)),
                Some(Biquad::high_shelf(srf, 2300.0, -2.8, 0.707)),
                None,
            ),
            AcousticProfile::WhisperSoft => (
                10.0f32.powf(-4.2 / 20.0),
                Some(Biquad::high_pass(srf, 165.0, 0.707)),
                Some(Biquad::high_shelf(srf, 3000.0, -2.8, 0.707)),
                None,
            ),
            AcousticProfile::AsideSoft => (10.0f32.powf(-2.2 / 20.0), None, None, None),
            AcousticProfile::HorrorDark => (
                10.0f32.powf(-0.4 / 20.0),
                Some(Biquad::peaking(srf, 132.0, 3.2, 0.75)),
                Some(Biquad::high_shelf(srf, 2200.0, -3.5, 0.707)),
                Some(Box::new(HorrorEcho::new(srf))),
            ),
        };

        Self {
            profile,
            gain,
            anti_glare,
            hf_smooth,
            lp_alpha,
            lp1: 0.0,
            lp2: 0.0,
            env_att,
            env_rel,
            env_low: 0.0,
            env_hi: 0.0,
            f1,
            f2,
            horror_echo,
        }
    }

    pub fn is_neutral(&self) -> bool {
        self.profile == AcousticProfile::Neutral
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        const RATIO_THRESH: f32 = 0.26;
        for s in samples.iter_mut() {
            // 1. Subtle studio anti-glare & ultrasonic smoothing
            let mut y = self.anti_glare.process(*s);
            y = self.hf_smooth.process(y);

            // 2. Complementary split (`low + hi == y`) dynamic de-harsh / de-esser
            self.lp1 += self.lp_alpha * (y - self.lp1);
            self.lp2 += self.lp_alpha * (self.lp1 - self.lp2);
            let low = self.lp2;
            let hi = y - low;

            let a_low = low.abs();
            let a_hi = hi.abs();
            self.env_low += if a_low > self.env_low {
                self.env_att * (a_low - self.env_low)
            } else {
                self.env_rel * (a_low - self.env_low)
            };
            self.env_hi += if a_hi > self.env_hi {
                self.env_att * (a_hi - self.env_hi)
            } else {
                self.env_rel * (a_hi - self.env_hi)
            };

            let ratio = self.env_hi / (self.env_low + 0.006);
            let g_hi = if ratio > RATIO_THRESH {
                (RATIO_THRESH / ratio).powf(0.70).clamp(0.48, 1.0)
            } else {
                1.0
            };
            y = low + g_hi * hi;

            // 3. Optional emotion contour (never boosts harsh > 2.5 kHz glare)
            if let Some(ref mut f1) = self.f1 {
                y = f1.process(y);
            }
            if let Some(ref mut f2) = self.f2 {
                y = f2.process(y);
            }
            if let Some(ref mut echo) = self.horror_echo {
                y = echo.step(y);
            }
            *s = soft_limit(y * self.gain);
        }
    }

    /// Flushes a smooth `240 ms` damped room tail at the end of a `HorrorDark` chunk
    /// so the midnight reflection decays naturally into suspense silences.
    /// Zero-cost empty `Vec` on all non-horror profiles.
    pub fn flush_tail(&mut self, sr: u32) -> Vec<f32> {
        if self.horror_echo.is_none() {
            return Vec::new();
        }
        let n = ((0.24 * sr as f64) as usize).max(1);
        let mut tail = vec![0.0f32; n];
        self.process_in_place(&mut tail);
        apply_cosine_fade_tail(&mut tail, ((0.04 * sr as f64) as usize).max(1));
        tail
    }
}

/// Applies the Clean-Voice de-harsh/de-esser, acoustic contour, and optional dark room tail
/// to a complete batch chunk.
pub fn apply_acoustic_profile(wav: &mut Vec<f32>, sr: u32, profile: AcousticProfile) {
    if wav.is_empty() {
        return;
    }
    let mut shaper = AcousticShaper::new(sr, profile);
    shaper.process_in_place(wav);
    let tail = shaper.flush_tail(sr);
    if !tail.is_empty() {
        wav.extend_from_slice(&tail);
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_lexicon_parses_neural_spoken_pause_span_and_preserves_unknown() {
        assert_eq!(
            classify_tag("[khúc khích]"),
            Some(TagAction::NeuralToken("<|emotion_1|>"))
        );
        assert_eq!(
            classify_tag("[haizz]"),
            Some(TagAction::NeuralToken("<|emotion_2|>"))
        );
        assert_eq!(
            classify_tag("[e hèm]"),
            Some(TagAction::NeuralToken("<|emotion_3|>"))
        );
        assert_eq!(
            classify_tag("[nghỉ 0.8s]"),
            Some(TagAction::ExplicitPause(0.8))
        );
        assert_eq!(
            classify_tag("[pause:500ms]"),
            Some(TagAction::ExplicitPause(0.5))
        );
        assert_eq!(classify_tag("[thì thầm]"), Some(TagAction::Span(SpanEmotion::Whisper)));
        assert_eq!(classify_tag("[buồn]"), Some(TagAction::Span(SpanEmotion::Sad)));
        assert_eq!(classify_tag("[giận]"), Some(TagAction::Span(SpanEmotion::Angry)));
        assert_eq!(classify_tag("[tức giận]"), Some(TagAction::Span(SpanEmotion::Angry)));
        assert_eq!(classify_tag("[gấp gáp]"), Some(TagAction::Span(SpanEmotion::Urgent)));
        assert_eq!(SpanEmotion::parse("gian").unwrap(), SpanEmotion::Angry);
        assert_eq!(SpanEmotion::parse("angry").unwrap(), SpanEmotion::Angry);
        assert_eq!(SpanEmotion::parse("gap_gap").unwrap(), SpanEmotion::Urgent);
        assert_eq!(classify_tag("[/emotion]"), Some(TagAction::Span(SpanEmotion::Neutral)));
        // Unrecognized bracketed citations must NOT be swallowed!
        assert_eq!(classify_tag("[1]"), None);
        assert_eq!(classify_tag("[TP.HCM]"), None);
        assert_eq!(classify_tag("[Hình 2]"), None);
    }

    #[test]
    fn context_classifier_distinguishes_story_dialogue_news_question_exclaim() {
        assert_eq!(classify_sentence_context("Đi đâu thế?", false), ContextKind::Question);
        assert_eq!(classify_sentence_context("Chạy ngay đi!", false), ContextKind::Exclaim);
        assert_eq!(
            classify_sentence_context("Chiều mưa hôm ấy, con phố trở nên lặng lẽ.", false),
            ContextKind::Reflective
        );
        assert_eq!(
            classify_sentence_context("Theo báo cáo, doanh thu tăng 15% đạt 4.200 tỷ đồng.", false),
            ContextKind::DataNews
        );
        assert_eq!(
            classify_sentence_context("— Em về đi nhé.", false),
            ContextKind::Dialogue
        );
        assert_eq!(
            classify_sentence_context("(đây là phần chú thích)", false),
            ContextKind::Aside
        );
    }

    #[test]
    fn acoustic_shaper_preserves_warm_body_tames_harsh_sibilance_and_whisper() {
        let rms = |xs: &[f32]| (xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32).sqrt();

        // 300 Hz warm vocal body passes through Neutral virtually untouched (< 0.15 dB)
        let warm: Vec<f32> = (0..4800)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 48000.0).sin())
            .collect();
        let mut neutral_warm = warm.clone();
        apply_acoustic_profile(&mut neutral_warm, 48000, AcousticProfile::Neutral);
        let warm_ratio = rms(&neutral_warm[480..]) / rms(&warm[480..]);
        assert!(
            (0.96..=1.02).contains(&warm_ratio),
            "warm body should stay transparent, got ratio={warm_ratio}"
        );

        // 5500 Hz piercing sibilance burst is dynamically attenuated by >= 3 dB (ratio <= 0.71)
        let harsh: Vec<f32> = (0..4800)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 5500.0 * (i as f32) / 48000.0).sin())
            .collect();
        let mut tamed = harsh.clone();
        apply_acoustic_profile(&mut tamed, 48000, AcousticProfile::Neutral);
        let harsh_ratio = rms(&tamed[960..]) / rms(&harsh[960..]);
        assert!(
            harsh_ratio <= 0.71,
            "5.5 kHz harsh sibilance should be dynamically tamed (>=3 dB), got ratio={harsh_ratio}"
        );

        let mut whisper = warm.clone();
        apply_acoustic_profile(&mut whisper, 48000, AcousticProfile::WhisperSoft);
        assert!(rms(&whisper) < rms(&warm) * 0.72, "whisper must attenuate");
        assert!(whisper.iter().all(|x| x.is_finite() && x.abs() <= 0.90));
    }

    #[test]
    fn context_markers_match_whole_words_only() {
        // `ủa` is a dialogue interjection; it must not fire inside `của`, `thuở`-like words.
        assert!(contains_marker("ủa, sao lại thế", "ủa"));
        assert!(contains_marker("thế à, ủa", "ủa"));
        assert!(!contains_marker("doanh thu của công ty", "ủa"));
        assert!(!contains_marker("con chó sủa", "ủa"));
        assert!(contains_marker("này, nghe đã", "này,"));
        assert!(contains_marker("thật hả? ừ", "hả?"));
        assert!(!contains_marker("bản tính anh ấy", "bản tin"));
        assert_eq!(
            classify_sentence_context("Doanh thu của công ty tăng mạnh.", false),
            ContextKind::Neutral
        );
        assert_eq!(
            classify_sentence_context("Ủa, hôm nay anh không đi làm.", false),
            ContextKind::Dialogue
        );
    }

    #[test]
    fn quoted_terms_are_not_dialogue() {
        for narration in [
            "Thị trường trái phiếu \"đóng băng\" khiến doanh nghiệp gặp khó.",
            "Chương trình “Vì ai đó cần bạn” góp phần xây dựng văn hóa giao thông.",
            "Trong trường hợp này, bệnh nhân cần nhập viện ngay.",
            "Anh quay lại bàn làm việc và tiếp tục xem tin tức.",
        ] {
            assert_eq!(classify_sentence_context(narration, false), ContextKind::Neutral, "{narration}");
        }
        for speech in [
            "Bác sĩ Tuệ nói: \"Lực lượng mỏng, các ca bệnh lại ngày một nhiều\".",
            "Tước Nhi kinh ngạc: “Ôi trời”.",
            "\"Ừ\" anh gật đầu rồi bước đi.",
            "Cô khẽ đáp, “Em biết rồi.”",
            "Ông cho biết \"việc mở khóa nguồn tài chính xanh là một thách thức chính ở Việt Nam\".",
            "Anh mỉm cười: “Em càng ngày càng đáng yêu.",
            "Này, lấy giùm tôi ly nước đi.",
        ] {
            assert_eq!(classify_sentence_context(speech, false), ContextKind::Dialogue, "{speech}");
        }
    }

    #[test]
    fn trailing_ellipsis_is_reflective_only_for_short_sentences() {
        assert_eq!(classify_sentence_context("Nếu anh ấy không về nữa thì…", false), ContextKind::Reflective);
        let list = "Cảng đẩy mạnh khai thác nguồn hàng xuất khẩu như nông sản, lâm sản, khoáng sản, thủy sản đông lạnh...";
        assert_eq!(classify_sentence_context(list, false), ContextKind::Neutral);
        // The longer pause after an ellipsis is kept either way.
        assert_eq!(classify_raw_boundary(list, false, Some(false)), RawBoundary::Ellipsis);
    }

    #[test]
    fn open_quote_carries_over_sentences_until_closed() {
        let sents: Vec<String> = [
            "Cô nói: “Nhà em xảy ra chuyện rồi.",
            "Anh về ngay đi.",
            "Em chờ ở cổng.”",
            "Rồi cô cúp máy.",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(sentences_inside_open_quote(&sents), vec![false, true, true, false]);

        // A stray opener must not turn the rest of a long paragraph into dialogue.
        let mut stray: Vec<String> = vec!["Tựa đề “dang dở.".to_string()];
        stray.extend((0..10).map(|i| format!("Câu kể số {i}.")));
        let inside = sentences_inside_open_quote(&stray);
        assert_eq!(inside.iter().filter(|b| **b).count(), MAX_QUOTE_CARRY_SENTENCES);
        assert!(!inside[stray.len() - 1]);
    }

    #[test]
    fn keyword_horror_is_gated() {
        let medical = "Bệnh nhân bị đau sau gáy kéo dài nhiều tuần.";
        assert_eq!(classify_sentence_context(medical, false), ContextKind::Neutral);
        assert_eq!(classify_sentence_context(medical, true), ContextKind::Horror);
        let ghost = "Có tiếng bước chân ngay ngoài nghĩa địa.";
        assert_eq!(classify_sentence_context(ghost, false), ContextKind::Neutral);
        assert_eq!(classify_sentence_context(ghost, true), ContextKind::Horror);
    }

    #[test]
    fn steered_emotions_get_no_tape_speed_or_eq_contour() {
        for e in [SpanEmotion::Happy, SpanEmotion::Sad, SpanEmotion::Angry, SpanEmotion::Urgent] {
            for expressive in [false, true] {
                let (style, temp, varispeed, _, acoustic, unpack) = span_profile(e, expressive, true);
                assert_eq!(style, [1.0, 0.0, 0.0]);
                assert_eq!(temp, 0.0);
                assert_eq!(varispeed, 1.0, "{e:?} must not be resampled");
                assert_eq!(acoustic, AcousticProfile::Neutral);
                assert!(!unpack);
            }
            // Without steering (v3-Nano) the post-processing profile is kept.
            let (_, _, varispeed, _, acoustic, _) = span_profile(e, false, false);
            assert_ne!(varispeed, 1.0);
            assert_ne!(acoustic, AcousticProfile::Neutral);
        }
        // Emotions without a measured direction are the same either way.
        for e in [
            SpanEmotion::Neutral,
            SpanEmotion::Whisper,
            SpanEmotion::Story,
            SpanEmotion::Serious,
            SpanEmotion::Horror,
        ] {
            assert_eq!(span_profile(e, false, true), span_profile(e, false, false));
        }
        // Sad slows the pauses down, urgent tightens them.
        assert!(span_profile(SpanEmotion::Sad, false, true).3 > 1.0);
        assert!(span_profile(SpanEmotion::Urgent, false, true).3 < 1.0);
    }

    #[test]
    fn escaped_bracket_is_read_aloud_not_parsed_as_tag() {
        let (runs, _) = split_paragraph_by_tags(
            r"Xem thêm ở mục \[tin tức] trên trang chủ. [vui] Hay quá!",
            SpanEmotion::Neutral,
        );
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].span_emotion, SpanEmotion::Neutral);
        assert_eq!(runs[0].raw_text, "Xem thêm ở mục [tin tức] trên trang chủ.");
        assert_eq!(runs[1].span_emotion, SpanEmotion::Happy);
        assert_eq!(runs[1].raw_text, "Hay quá!");
    }

    #[test]
    fn split_paragraph_preserves_explicit_pauses_and_unknown_brackets() {
        let (runs, _) = split_paragraph_by_tags(
            "[kể chuyện] Theo tài liệu [1], trời tối dần. [nghỉ 0.8s] [thì thầm] Im lặng nào!",
            SpanEmotion::Neutral,
        );
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].span_emotion, SpanEmotion::Story);
        assert!(runs[0].raw_text.contains("[1]"));
        assert_eq!(runs[0].explicit_pause_after, Some(0.8));
        assert_eq!(runs[1].span_emotion, SpanEmotion::Whisper);
        assert!(runs[1].raw_text.contains("Im lặng nào!"));
    }

    #[test]
    fn varispeed_stream_matches_batch_and_shifts_duration() {
        let sr = 48_000usize;
        let src: Vec<f32> = (0..sr)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 180.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        for rate in [0.895f32, 1.0, 1.045] {
            let batch = varispeed_sinc(&src, rate);
            let expected_len = (src.len() as f64 / rate as f64).round() as usize;
            assert!(
                batch.len().abs_diff(expected_len) <= 2,
                "varispeed rate={rate}: len={} vs expected={expected_len}",
                batch.len()
            );
            let mut stream = VarispeedStream::new(rate);
            let mut streamed = Vec::new();
            let chunk_sizes = [313usize, 1024, 511, 2048, 777];
            let mut off = 0usize;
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
                "VarispeedStream must match batch varispeed_sinc bit-for-bit at rate={rate}"
            );
        }
    }

    #[test]
    fn horror_mode_clause_splits_and_echo_tail_is_clean() {
        assert_eq!(
            SpanEmotion::parse("kinh_di").unwrap(),
            SpanEmotion::Horror
        );
        assert_eq!(
            classify_tag("[kinh dị]"),
            Some(TagAction::Span(SpanEmotion::Horror))
        );
        assert_eq!(
            classify_tag("[cười lạnh]"),
            Some(TagAction::NeuralToken("<|emotion_1|>"))
        );
        let clauses = split_horror_clauses(
            "Ngoài khung cửa sổ cuối dãy, tiếng gió rít qua khe gỗ mục nghe hệt như tiếng ai đang khóc thầm…",
        );
        assert_eq!(clauses.len(), 2, "long horror sentence should split at clause comma");
        assert!(effective_readable_chars(&clauses[0].0) >= 24);
        assert!(effective_readable_chars(&clauses[1].0) >= 24);

        let sr = 48_000u32;
        let mut wav: Vec<f32> = (0..12_000)
            .map(|i| 0.30 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        apply_acoustic_profile(&mut wav, sr, AcousticProfile::HorrorDark);
        assert!(wav.len() > 12_000 + 10_000, "HorrorDark should append 240 ms damped echo tail");
        assert!(wav.iter().all(|x| x.is_finite() && x.abs() <= 0.90));
        let tail_end_rms = (wav[wav.len() - 480..]
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / 480.0)
            .sqrt();
        assert!(tail_end_rms < 0.01, "echo tail must fade cleanly, got {tail_end_rms}");
    }
}
