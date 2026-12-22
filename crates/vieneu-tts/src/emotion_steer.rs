//! Điều khiển cảm xúc bằng cách dịch `speaker_emb` 192 chiều của v3-Turbo theo một
//! "hướng cảm xúc" trước khi sinh mã âm thanh.
//!
//! Ở v3-Turbo, phong cách nói (cao độ, nhịp, độ căng) được mang trong `speaker_emb`: nó
//! qua `speaker_anchor` rồi cộng vào mọi hàng của prompt. Dịch vector này theo hướng
//! "giọng có cảm xúc trừ giọng trung tính" khiến chính model sinh ngữ điệu khác, không
//! cần hậu kỳ (đổi tốc độ băng, EQ) và không đổi thời gian render.
//!
//! Ba hướng `HAPPY`, `SAD`, `ANGRY` là hiệu trung bình, tính trong từng người nói, giữa
//! embedding clip có cảm xúc và clip trung tính của cùng người đó, lấy trung bình trên
//! 29–36 người nói của bộ dữ liệu ViSEC (Thanh et al., ICASSP 2024, CC-BY-4.0), qua
//! `speaker_encoder.onnx` của v3-Turbo, rồi chuẩn hoá về độ dài 1. Chỉ dùng cho v3-Turbo
//! (embedding 192 chiều); model khác giữ nguyên embedding.

use std::borrow::Cow;

use crate::prosody::SpanEmotion;

/// Số chiều `speaker_emb` của v3-Turbo.
pub const EMB_DIM: usize = 192;

/// Chuẩn L2 tham chiếu của `speaker_emb` mà các liều (`dose`) bên dưới được đo.
const DOSE_REF_NORM: f32 = 12.4;

/// Cosine từ đó trở lên thì coi mẫu `--emotion-ref` là cùng người nói với giọng đang dùng.
/// Trên ViSEC, clip trung tính và clip có cảm xúc của cùng một người có cosine trung vị 0.51
/// (phân vị 25%: 0.40), còn hai người khác nhau có trung vị 0.19 (phân vị 95%: 0.40).
pub const SAME_SPEAKER_COS: f32 = 0.55;

/// Cosine từ đó trở xuống thì coi mẫu `--emotion-ref` là người nói khác. Đặt sát phân vị
/// 95% của cặp khác người để hai giọng khác nhau nhưng na ná không bị trộn quá tay.
pub const OTHER_SPEAKER_COS: f32 = 0.35;

/// Trọng số trộn mặc định khi mẫu `--emotion-ref` là người nói khác: mức cao nhất mà độ
/// giống giọng gốc đo được gần như giữ nguyên (0.74–0.78 so với 0.80 khi không trộn). Ở
/// mức này cảm xúc của mẫu gần như không sang; muốn lấy cảm xúc của người khác thì phải
/// tăng trọng số và chấp nhận lệch màu giọng (0.7 → độ giống còn 0.37–0.44).
pub const CROSS_SPEAKER_REF_WEIGHT: f32 = 0.35;

static HAPPY: [f32; EMB_DIM] = [
    0.036740, 0.077455, -0.071361, 0.074810, -0.034678, 0.022851, 0.094594, -0.008484,
    0.113843, -0.001150, -0.036007, 0.071830, -0.149202, 0.038184, 0.104352, -0.138132,
    0.013580, 0.067958, -0.051785, -0.061580, -0.063757, -0.013859, 0.128007, 0.022961,
    -0.054776, -0.111339, -0.072520, -0.027720, -0.178041, 0.044421, 0.020052, -0.038950,
    0.021886, 0.106417, -0.081968, 0.124770, 0.026461, 0.144503, 0.029621, -0.033455,
    0.026997, 0.117406, -0.006133, -0.011072, 0.062353, -0.060554, 0.007545, -0.107758,
    0.014996, -0.011332, 0.041689, -0.018624, 0.145314, 0.054993, 0.049581, -0.059552,
    0.037430, -0.022865, 0.093506, -0.044648, 0.002464, 0.017889, -0.030928, 0.016882,
    0.037074, -0.125118, -0.065292, 0.058752, -0.055547, 0.071791, 0.024309, 0.067240,
    0.062895, 0.013806, 0.074112, 0.063534, 0.083692, -0.034886, -0.004976, -0.065854,
    -0.126271, 0.056157, -0.100686, 0.101731, -0.069484, -0.062841, 0.058443, -0.103285,
    0.007570, 0.063726, -0.061250, -0.022055, 0.148053, 0.013152, 0.119140, 0.019491,
    0.153898, 0.035532, 0.078100, 0.013254, 0.131349, 0.012628, 0.089726, -0.132292,
    0.001472, 0.032209, 0.117539, 0.038536, -0.024056, -0.034659, 0.064583, 0.026831,
    0.046779, 0.024176, -0.066744, -0.041892, -0.025014, 0.005955, 0.061988, 0.028178,
    0.057539, -0.023236, 0.060319, 0.063019, 0.045443, 0.032131, -0.086095, -0.122070,
    -0.049150, -0.137883, -0.042065, -0.019042, -0.056831, 0.110159, -0.086221, -0.005923,
    -0.139827, 0.096542, 0.092120, -0.093184, -0.009285, 0.071069, -0.084002, -0.018536,
    -0.130928, 0.018213, 0.104507, -0.065911, 0.074761, 0.056692, -0.044849, 0.064561,
    0.071851, -0.042262, -0.063572, -0.091731, 0.031825, -0.040694, 0.062123, -0.073904,
    0.062893, 0.024433, -0.031223, -0.094327, -0.038368, 0.104360, 0.020062, -0.120946,
    0.100852, -0.005906, 0.003012, 0.040743, -0.005606, 0.067070, 0.006499, 0.033900,
    0.005579, -0.031629, 0.077406, 0.038770, -0.092367, 0.067187, 0.198494, -0.092893,
    0.138881, 0.001534, 0.089407, 0.008217, 0.024353, -0.052360, 0.066900, -0.042857,
];

static SAD: [f32; EMB_DIM] = [
    0.055576, -0.048554, -0.000587, 0.006395, -0.019162, 0.071214, 0.116703, 0.014136,
    0.002922, -0.049276, 0.023927, -0.013289, -0.103127, 0.042814, -0.001235, 0.044631,
    0.027862, -0.186898, 0.005291, -0.083148, 0.000063, -0.200692, -0.007664, 0.108155,
    -0.020434, -0.084086, -0.053400, -0.115140, -0.029305, -0.112496, -0.111996, 0.143945,
    0.198457, 0.017626, -0.096540, 0.013867, 0.067026, -0.017846, 0.102606, -0.037372,
    -0.061916, -0.021844, -0.105345, 0.057517, -0.108954, 0.042490, -0.021959, -0.022479,
    -0.046785, -0.102819, 0.122991, 0.017756, 0.079477, 0.062088, -0.043007, 0.013399,
    0.025972, 0.100961, -0.007789, -0.066521, 0.090919, 0.035261, -0.025415, -0.099733,
    0.006858, 0.074005, 0.094115, 0.089965, -0.023718, 0.144826, 0.094780, -0.049321,
    -0.089349, 0.081276, -0.053887, 0.061806, 0.138928, 0.075242, -0.043969, -0.073553,
    0.028447, 0.052244, 0.083312, -0.024462, -0.043733, 0.022864, -0.026958, -0.061269,
    -0.009404, 0.082995, -0.073945, 0.004824, 0.000683, 0.020859, -0.047038, -0.064021,
    0.010035, -0.122400, 0.005616, -0.072440, -0.008124, 0.017707, 0.059385, 0.068153,
    -0.123366, -0.033280, -0.114575, 0.028191, 0.093302, 0.024187, 0.072852, 0.127384,
    -0.058099, 0.109783, -0.042988, -0.003214, -0.028036, 0.050281, 0.112940, -0.081632,
    0.046461, -0.018212, -0.010764, -0.010374, 0.027786, 0.052865, -0.098414, -0.077671,
    0.047147, 0.025896, 0.086604, 0.000369, 0.040076, -0.027792, -0.070198, 0.033153,
    0.025225, 0.071957, -0.090488, 0.080055, -0.015060, 0.003165, 0.001378, -0.066677,
    -0.050838, 0.024643, -0.145614, -0.006602, 0.141427, -0.027563, 0.094390, 0.001901,
    -0.166180, 0.009516, -0.107815, 0.000347, 0.088646, -0.004032, -0.050298, -0.013771,
    0.051989, -0.030125, -0.092104, -0.027628, -0.074255, -0.003436, -0.051264, 0.030882,
    -0.069923, 0.091809, 0.098604, -0.003297, -0.038207, 0.072287, -0.053362, 0.145218,
    0.019543, -0.108792, -0.052183, -0.001169, -0.043475, 0.050558, -0.031835, 0.026028,
    -0.059644, 0.006465, 0.022868, 0.166625, -0.154347, 0.002830, -0.007175, 0.136720,
];

static ANGRY: [f32; EMB_DIM] = [
    0.002581, -0.031152, -0.053794, -0.027144, -0.120330, 0.131281, 0.093748, -0.043725,
    -0.053470, 0.134031, 0.098154, 0.061416, 0.052872, 0.122729, 0.015672, 0.022450,
    0.150107, -0.007518, -0.013997, 0.001201, 0.119205, -0.146688, 0.048217, -0.057480,
    -0.058582, 0.034853, 0.006383, 0.054691, -0.118644, 0.088498, 0.037601, 0.001254,
    0.030219, 0.134144, 0.045570, -0.038376, 0.137022, -0.025256, -0.034133, -0.053450,
    -0.013785, 0.114181, 0.036948, 0.039802, 0.095444, -0.067868, -0.040099, -0.082852,
    0.139963, 0.044353, -0.035872, -0.054550, 0.061715, 0.027810, 0.056556, -0.110862,
    -0.023767, -0.125953, 0.000870, -0.023066, 0.035009, -0.047185, 0.044260, -0.040690,
    -0.062700, -0.122324, 0.011610, -0.030237, -0.042038, 0.025047, -0.060826, 0.038928,
    0.028860, 0.136115, 0.178249, -0.083739, -0.000868, 0.008652, -0.084006, -0.021760,
    0.070782, 0.099562, 0.072844, 0.090277, -0.016988, 0.059442, -0.053847, -0.009015,
    0.021246, 0.134001, 0.041383, 0.165992, 0.078503, 0.053197, 0.041596, -0.015990,
    -0.063150, 0.009275, 0.045514, -0.074768, 0.006798, 0.034723, -0.118703, 0.101495,
    0.053244, 0.139016, 0.057728, -0.030339, 0.075517, -0.102625, 0.079711, 0.022712,
    -0.037581, 0.096758, -0.067535, 0.010051, 0.038484, 0.083175, 0.113760, 0.066105,
    -0.031133, -0.001075, 0.033762, 0.083734, 0.033345, -0.101156, -0.099044, 0.060562,
    -0.082919, -0.019916, -0.058044, 0.059409, 0.054648, 0.121548, 0.042470, -0.123122,
    -0.065321, 0.010369, -0.040745, -0.080351, 0.057844, -0.071769, -0.004953, -0.125527,
    -0.126905, 0.001904, 0.086108, 0.012472, 0.031871, 0.054565, -0.067644, -0.077893,
    -0.009118, 0.018416, -0.010100, -0.060161, 0.027600, -0.059424, 0.050386, -0.030969,
    0.065679, 0.044189, 0.048889, -0.067819, 0.072696, 0.031380, 0.147676, -0.101959,
    0.103472, -0.046886, 0.032290, -0.079733, -0.085824, -0.020941, 0.054565, 0.095919,
    -0.035900, 0.063235, -0.000667, -0.002666, -0.051163, 0.079554, 0.001131, -0.152395,
    0.011184, -0.107431, 0.041663, -0.092727, 0.111162, -0.018988, 0.037670, 0.012742,
];

/// Công thức dịch cho một cảm xúc: trọng số trên ba hướng gốc và liều (đơn vị của
/// `speaker_emb` ở chuẩn [`DOSE_REF_NORM`]) khi `strength = 1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteerRecipe {
    pub happy: f32,
    pub sad: f32,
    pub angry: f32,
    pub dose: f32,
}

/// Công thức dịch của `emotion`, hoặc `None` nếu cảm xúc đó không dùng steering.
pub fn recipe(emotion: SpanEmotion) -> Option<SteerRecipe> {
    let r = |happy, sad, angry, dose| Some(SteerRecipe { happy, sad, angry, dose });
    match emotion {
        SpanEmotion::Happy => r(1.0, 0.0, 0.0, 9.0),
        SpanEmotion::Sad => r(0.0, 1.0, -1.0, 9.0),
        SpanEmotion::Angry => r(0.0, 0.0, 1.0, 9.0),
        SpanEmotion::Urgent => r(0.0, 0.0, 1.0, 5.0),
        SpanEmotion::Neutral
        | SpanEmotion::Whisper
        | SpanEmotion::Story
        | SpanEmotion::Serious
        | SpanEmotion::Horror => None,
    }
}

/// `true` khi `emotion` được tạo bằng steering embedding.
pub fn is_steered(emotion: SpanEmotion) -> bool {
    recipe(emotion).is_some()
}

/// Liều steering thực tế của `emotion` ở cường độ `strength` (0 khi không steering).
pub fn effective_dose(emotion: SpanEmotion, strength: f32) -> f32 {
    match recipe(emotion) {
        Some(r) if strength.is_finite() && strength > 0.0 => r.dose * strength,
        _ => 0.0,
    }
}

fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Cosine giữa hai vector cùng số chiều (0 nếu một trong hai rỗng hoặc bằng 0).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let (na, nb) = (l2(a), l2(b));
    if na < 1e-6 || nb < 1e-6 {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (na * nb)
}

/// Hướng đơn vị của `recipe` trong không gian `speaker_emb`.
fn direction(recipe: SteerRecipe) -> Option<[f32; EMB_DIM]> {
    let mut d = [0.0f32; EMB_DIM];
    for (k, slot) in d.iter_mut().enumerate() {
        *slot = recipe.happy * HAPPY[k] + recipe.sad * SAD[k] + recipe.angry * ANGRY[k];
    }
    let n = l2(&d);
    if n < 1e-6 {
        return None;
    }
    for v in d.iter_mut() {
        *v /= n;
    }
    Some(d)
}

/// Dịch `emb` theo hướng của `emotion` với cường độ `strength` (1.0 = liều đã đo), giữ
/// nguyên chuẩn L2. Trả lại `emb` không đổi khi cảm xúc không dùng steering, `strength`
/// không dương, hoặc `emb` không phải embedding 192 chiều của v3-Turbo.
pub fn steer_speaker_emb(emb: &[f32], emotion: SpanEmotion, strength: f32) -> Cow<'_, [f32]> {
    let Some(recipe) = recipe(emotion) else {
        return Cow::Borrowed(emb);
    };
    if emb.len() != EMB_DIM || strength.is_nan() || strength <= 0.0 {
        return Cow::Borrowed(emb);
    }
    let Some(dir) = direction(recipe) else {
        return Cow::Borrowed(emb);
    };
    let norm = l2(emb);
    if norm < 1e-6 {
        return Cow::Borrowed(emb);
    }
    let step = recipe.dose * strength * norm / DOSE_REF_NORM;
    let mut out: Vec<f32> = emb.iter().zip(dir.iter()).map(|(e, d)| e + step * d).collect();
    let scale = norm / l2(&out).max(1e-6);
    for v in out.iter_mut() {
        *v *= scale;
    }
    Cow::Owned(out)
}

/// Trọng số trộn mặc định cho `--emotion-ref`: lấy trọn embedding của mẫu khi mẫu là
/// cùng người nói (giữ giọng, lấy trọn cảm xúc), khác người thì chỉ trộn nhẹ để không
/// lệch màu giọng, và nội suy tuyến tính ở khoảng giữa hai ngưỡng.
pub fn auto_ref_weight(target: &[f32], reference: &[f32]) -> f32 {
    let t = ((cosine(target, reference) - OTHER_SPEAKER_COS)
        / (SAME_SPEAKER_COS - OTHER_SPEAKER_COS))
        .clamp(0.0, 1.0);
    CROSS_SPEAKER_REF_WEIGHT + (1.0 - CROSS_SPEAKER_REF_WEIGHT) * t
}

/// Trộn `target` với `reference` theo `weight` (0 = giữ `target`, 1 = lấy `reference`)
/// trên mặt cầu đơn vị rồi trả về ở chuẩn L2 của `target`. Trả lại `target` khi hai
/// vector khác số chiều hoặc `weight` không dương.
pub fn blend_speaker_emb(target: &[f32], reference: &[f32], weight: f32) -> Vec<f32> {
    let w = if weight.is_nan() { 0.0 } else { weight.clamp(0.0, 1.0) };
    let (nt, nr) = (l2(target), l2(reference));
    if target.len() != reference.len() || w <= 0.0 || nt < 1e-6 || nr < 1e-6 {
        return target.to_vec();
    }
    let mut out: Vec<f32> = target
        .iter()
        .zip(reference)
        .map(|(t, r)| (1.0 - w) * t / nt + w * r / nr)
        .collect();
    let n = l2(&out);
    if n < 1e-6 {
        return target.to_vec();
    }
    for v in out.iter_mut() {
        *v *= nt / n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_emb() -> Vec<f32> {
        (0..EMB_DIM).map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.13).collect()
    }

    #[test]
    fn base_directions_are_unit_vectors() {
        for d in [&HAPPY, &SAD, &ANGRY] {
            assert!((l2(d) - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn steering_keeps_norm_and_moves_toward_direction() {
        let emb = sample_emb();
        let dir = direction(recipe(SpanEmotion::Angry).unwrap()).unwrap();
        let before: f32 = emb.iter().zip(dir.iter()).map(|(a, b)| a * b).sum();
        let mid = steer_speaker_emb(&emb, SpanEmotion::Angry, 0.5);
        let full = steer_speaker_emb(&emb, SpanEmotion::Angry, 1.0);
        let proj = |v: &[f32]| v.iter().zip(dir.iter()).map(|(a, b)| a * b).sum::<f32>();
        assert!((l2(&full) - l2(&emb)).abs() < 1e-3);
        assert!(proj(&mid) > before && proj(&full) > proj(&mid));
        assert!(cosine(&emb, &full) > 0.5, "giọng gốc vẫn chiếm ưu thế");
    }

    #[test]
    fn steering_is_identity_when_not_applicable() {
        let emb = sample_emb();
        for e in [
            SpanEmotion::Neutral,
            SpanEmotion::Whisper,
            SpanEmotion::Story,
            SpanEmotion::Serious,
            SpanEmotion::Horror,
        ] {
            assert!(matches!(steer_speaker_emb(&emb, e, 1.0), Cow::Borrowed(_)));
        }
        assert!(matches!(steer_speaker_emb(&emb, SpanEmotion::Happy, 0.0), Cow::Borrowed(_)));
        assert!(matches!(steer_speaker_emb(&emb[..64], SpanEmotion::Happy, 1.0), Cow::Borrowed(_)));
    }

    #[test]
    fn effective_dose_follows_recipe_and_strength() {
        assert_eq!(effective_dose(SpanEmotion::Angry, 1.0), 9.0);
        assert_eq!(effective_dose(SpanEmotion::Urgent, 2.0), 10.0);
        assert_eq!(effective_dose(SpanEmotion::Happy, 0.0), 0.0);
        assert_eq!(effective_dose(SpanEmotion::Horror, 1.0), 0.0);
    }

    #[test]
    fn urgent_is_a_milder_angry() {
        let emb = sample_emb();
        let urgent = steer_speaker_emb(&emb, SpanEmotion::Urgent, 1.0);
        let angry = steer_speaker_emb(&emb, SpanEmotion::Angry, 1.0);
        assert!(cosine(&emb, &urgent) > cosine(&emb, &angry));
    }

    #[test]
    fn reference_blend_endpoints_and_auto_weight() {
        let target = sample_emb();
        let other: Vec<f32> = (0..EMB_DIM).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.2).collect();
        assert_eq!(blend_speaker_emb(&target, &other, 0.0), target);
        let full = blend_speaker_emb(&target, &other, 1.0);
        assert!(cosine(&full, &other) > 0.999);
        assert!((l2(&full) - l2(&target)).abs() < 1e-3);
        let half = blend_speaker_emb(&target, &other, 0.5);
        assert!(cosine(&half, &target) > cosine(&full, &target));
        assert_eq!(blend_speaker_emb(&target, &other[..10], 0.7), target);

        assert_eq!(auto_ref_weight(&target, &target), 1.0);
        assert!(cosine(&target, &other) < OTHER_SPEAKER_COS);
        assert_eq!(auto_ref_weight(&target, &other), CROSS_SPEAKER_REF_WEIGHT);
        // Between the two thresholds the weight rises with similarity.
        let near = blend_speaker_emb(&target, &other, 0.65);
        let c = cosine(&target, &near);
        assert!(c > OTHER_SPEAKER_COS && c < SAME_SPEAKER_COS, "cos = {c}");
        let w = auto_ref_weight(&target, &near);
        assert!(w > CROSS_SPEAKER_REF_WEIGHT && w < 1.0);
    }
}
