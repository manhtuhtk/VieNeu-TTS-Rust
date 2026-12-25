mod server;

use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::{
    io::{self, Write as _},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};
use vieneu_tts::{
    BackendPreference, DEFAULT_IDLE_TIMEOUT_SECS, DownloadOptions, ModelVariant,
    OrtDownloadFlavor, SeaG2pPipeline, SynthOverrides, SynthParams, VieNeuEngine, VieNeuTokenizer,
    VoiceProfile, auto_candle_threads, candle_compiled_accelerators, configure_candle_threads,
    cpu_threads, default_base_checkpoint_dir, default_codec_dir, default_enhanced_checkpoint_dir,
    default_nano_checkpoint_dir, default_q8_gguf_path, detect_system_memory_mb,
    download_models_with_options, has_cuda_onnx_provider, host_simd_label, is_variant_ready,
    load_preset_voice_catalog, load_preset_voice_catalog_for_variant, max_expected_frames,
    parse_device_preference_str, phonemize_text_with_emotions,
    preclean_models_dir, resolve_default_want_gpu_from_env, resolve_ffmpeg, resolve_home,
    resolve_nano_voices_json, resolve_onnxruntime_lib, resolve_preset_voices_json,
    resolve_sea_g2p_dict, syllable_count, vietnamese_to_slug, write_wav_pcm16_mono,
};

fn print_usage() {
    println!(
        r#"VieNeu-TTS-Rust v{ver} — Multi-Backend Pure-Rust Candle + Dynamic ORT (CLI + OpenAI HTTP API)

CÁCH DÙNG:
  vieneu <lệnh> [tuỳ chọn]

CÁC LỆNH:
  serve      Khởi chạy HTTP API Server chuẩn OpenAI (/v1/audio/speech, streaming, voice clone)
  download   Tải model từ HuggingFace (.safetensors / .gguf / v3-Nano / custom --hf-repo) & sea_g2p.bin
  info       Kiểm tra tăng tốc Candle (CPU/CUDA/Metal/Accelerate), ONNX Runtime & trạng thái model
  voices     Liệt kê 33 giọng v3-Turbo (hoặc 11 giọng v3-Nano với `--model nano`) & giọng clone đã lưu
  g2p        Chuẩn hoá văn bản, chia đoạn, phiên âm IPA và mã hoá token
  speak      Tổng hợp giọng đọc (batch) ra tệp WAV (48 kHz v3-Turbo / 24 kHz v3-Nano)
  stream     Tổng hợp cuốn chiếu độ trễ thấp ra WAV hoặc --raw-stdout
  clone      Nhân bản giọng từ tệp mẫu (.wav/.mp3/.m4a), lưu vào voices/<id>.json hoặc file rời, chấm SECS
  worker     Chạy daemon JSON-lines qua stdin/stdout (tự giải phóng RAM sau 20s nhàn rỗi)

TUỲ CHỌN CHUNG:
  --home <dir>                Ghi đè thư mục gốc (mặc định tự dò VIENEU_HOME / cạnh exe / cwd)
  --backend <auto|candle|onnx> Chọn runtime (mặc định: auto = ưu tiên Candle thuần Rust, 0 phụ thuộc ORT)
  --model <base|q8|nano|enhanced|path> Chọn model (mặc định: base; q8 = GGUF ~186 MB; nano = 24 kHz VPS nhẹ)
  --checkpoint <path>         Trỏ tới thư mục checkpoint (.safetensors / onnx_update) hoặc tệp `.gguf`
  --auto-download             Tự động tải model còn thiếu từ HuggingFace trước khi chạy (cả tài nguyên clone nếu gọi `clone`)
  --device <cpu|gpu>          Chọn thiết bị thực thi (mặc định: cpu — CPU-first trên mọi nền tảng; hoặc đặt VIENEU_DEVICE)
  --cpu                       Chạy trên CPU (mặc định; dùng để ghi đè VIENEU_DEVICE=gpu)
  --gpu, --cuda               Bật tăng tốc GPU (tuỳ chọn thêm: Apple Metal trên macOS arm64; NVIDIA CUDA với
                              Docker :cuda12, tự build `--features cuda`, hoặc sau `download --ort cuda --backend onnx`)
  --threads <N>               Số luồng CPU cho Candle & ONNX intra-op (0 = tự động theo CPU thực cấp, tối đa 16 luồng)
  --idle-timeout <giây>       Tự giải phóng model khỏi RAM/VRAM khi nhàn rỗi (mặc định: 20; đặt 0 để giữ luôn)
  --max-batch-size <1–64>     Kích thước batch động cho Candle v3-Turbo (GPU mặc định: 32, CPU: 1; hoặc VIENEU_MAX_BATCH_SIZE)
  --max-streams <1–64>        Số luồng stream đồng thời trên Candle v3-Turbo (GPU mặc định: 16, CPU: 1; hoặc VIENEU_MAX_STREAMS)
  --no-cuda-graphs            Tắt CUDA Graph capture/replay trên GPU CUDA (hoặc VIENEU_CUDA_GRAPHS=0)
  -b, -m                      Viết tắt của --backend, --model

THAM SỐ TỔNG HỢP (speak, stream, clone; với serve/worker là giá trị mặc định, request ghi đè được):
  --seed <u64>                Hạt giống ngẫu nhiên để tái lập kết quả
  --temp <0–1.5>              Nhiệt độ lấy mẫu (mặc định 0.8)
  --top-k <0–100>             Top-k (mặc định 25)
  --top-p <0.1–1>             Top-p (mặc định 0.95)
  --rep-penalty <1–2>         Phạt lặp (mặc định 1.2)
  --rep-window <0–256>        Số frame xét phạt lặp (mặc định 64)
  --max-new-frames <50–1200>  Trần số frame mỗi đoạn (mặc định 300)
  --max-chars <60–400>        Độ dài tối đa mỗi đoạn văn bản (mặc định 180)
  --babble-retries <0–3>      Số lần thử lại khi phát hiện lảm nhảm (mặc định 2)
  --clone-candidates <1–4>    Số ứng viên chấm SECS cho giọng clone trên v3-Turbo (mặc định 4; đặt 1 để tắt rerank)
  --no-denoise                Tắt khử nhiễu giọng mẫu khi nhân bản
  --no-ref-codes              Không dùng mã tham chiếu của giọng
  --speed <0.5–2>             Tốc độ đọc giữ nguyên cao độ giọng (mặc định 1.0; hỗ trợ mọi model)
  --prosody <auto|expressive|off>  Ngữ cảnh -> ngữ điệu tự động (chính thức; mặc định bật: auto)
  --style <auto|tu_nhien|tin_tuc|doc_truyen>  Phong cách đọc neural cho v3-Turbo (mặc định: auto)
  --emotion <neutral|vui|buon|gian|gap_gap|thi_tham|ke_chuyen|kinh_di|trang_trong>  [Thử nghiệm] Sắc thái cảm xúc toàn văn bản
                              vui/buon/gian/gap_gap trên v3-Turbo: model tự đổi ngữ điệu (dịch speaker embedding);
                              thi_tham/ke_chuyen/kinh_di/trang_trong: hiệu ứng hậu kỳ (tốc độ băng + EQ)
  --emotion-strength <0–2>    [Thử nghiệm] Cường độ của vui/buon/gian/gap_gap trên v3-Turbo (mặc định 1.0; 0 = tắt)
  --emotion-ref <giọng|id|tệp>  [Thử nghiệm] Lấy cảm xúc từ giọng khác hoặc tệp âm thanh. Mẫu cùng người nói: lấy trọn;
                              khác người: chỉ trộn nhẹ để giữ màu giọng -v. Tệp âm thanh cần `download --with-clone`
  --emotion-ref-weight <0–1|auto>  [Thử nghiệm] Tỉ lệ trộn giọng của mẫu --emotion-ref (auto: 1.0 cùng người … 0.35 khác người)
  --steps <1–64> --cfg <0–10> --sway <-2–2>  Flow-matching cho `--model nano`
  Giá trị ngoài khoảng được tự kẹp về biên; giá trị sai kiểu báo lỗi.

Xem tuỳ chọn riêng của từng lệnh: vieneu <lệnh> --help

VÍ DỤ NHANH:
  # 1. Tải model mặc định Pure-Rust Candle (.safetensors — KHÔNG cần tải ONNX Runtime):
  vieneu download --model base

  # 2. Tải bản nén lượng tử GGUF Q8_0 gọn nhẹ (1 file duy nhất 179 MiB / ~186 MB tổng, gồm cả model + MOSS codec):
  vieneu download --model q8
  vieneu speak --model q8 -v hai_dang -t "Xin chào từ VieNeu GGUF thuần Rust!" -o q8.wav

  # 3. Tải model VieNeu-TTS-v3-Nano siêu nhẹ 48M tham số (24 kHz cho VPS 1-2 vCPU):
  vieneu download --model nano
  vieneu speak --model nano -v minh_quan -t "Xin chào từ VieNeu Nano siêu nhẹ!" -o nano.wav

  # 4. Tải bất kỳ model fine-tune VieNeu nào từ HuggingFace:
  vieneu download --hf-repo <owner/repo>

  # 5. Nhân bản giọng mới (cần thêm speaker_encoder.onnx + ORT qua `--with-clone`):
  vieneu download --model base --with-clone
  vieneu clone --ref sample.wav --id my_voice --name "Giọng Tôi" -t "Thử giọng nhân bản." -o clone.wav

  # 6. Mở HTTP API Server chuẩn OpenAI (tự giải phóng RAM sau 20s nhàn rỗi):
  vieneu serve --host 127.0.0.1 --port 8080
"#,
        ver = env!("CARGO_PKG_VERSION")
    );
}

fn parse_batch_limit(raw: &str, flag: &str) -> Result<usize, String> {
    let v: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("{flag} phải là số nguyên từ 1 đến 64."))?;
    if v == 0 {
        return Err(format!("{flag} phải >= 1 (tối đa 64)."));
    }
    Ok(v.clamp(1, 64))
}

fn parse_env_bool_default(name: &str, default: bool) -> bool {
    let Ok(raw) = std::env::var(name) else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

fn apply_engine_batch_config(engine: &mut VieNeuEngine, common: &CommonOpts) {
    let max_batch = common
        .max_batch_size
        .unwrap_or_else(|| engine.max_batch_size());
    let max_streams = common.max_streams.unwrap_or_else(|| engine.max_streams());
    let graphs = common.use_cuda_graphs && engine.use_cuda_graphs();
    engine.set_batch_config(max_batch, max_streams, graphs);
}

struct CommonOpts {
    home_override: Option<PathBuf>,
    variant: ModelVariant,
    backend: BackendPreference,
    want_cuda: bool,
    auto_download: bool,
    threads: usize,
    idle_timeout_secs: u64,
    max_batch_size: Option<usize>,
    max_streams: Option<usize>,
    use_cuda_graphs: bool,
    seed: Option<u64>,
    params: SynthParams,
    /// Synthesis knobs given on the command line (also the defaults of `serve` / `worker`).
    overrides: SynthOverrides,
}

impl Default for CommonOpts {
    fn default() -> Self {
        let variant = std::env::var("VIENEU_MODEL")
            .ok()
            .and_then(|s| ModelVariant::from_label(&s).ok())
            .unwrap_or_default();
        let backend = std::env::var("VIENEU_BACKEND")
            .ok()
            .and_then(|s| BackendPreference::from_label(&s).ok())
            .unwrap_or_default();
        let idle_timeout_secs = std::env::var("VIENEU_IDLE_TIMEOUT")
            .or_else(|_| std::env::var("VIENEU_IDLE_TIMEOUT_SECS"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS);
        let max_batch_size = std::env::var("VIENEU_MAX_BATCH_SIZE")
            .ok()
            .and_then(|s| parse_batch_limit(&s, "VIENEU_MAX_BATCH_SIZE").ok());
        let max_streams = std::env::var("VIENEU_MAX_STREAMS")
            .ok()
            .and_then(|s| parse_batch_limit(&s, "VIENEU_MAX_STREAMS").ok());
        let use_cuda_graphs = parse_env_bool_default("VIENEU_CUDA_GRAPHS", true);
        Self {
            home_override: None,
            variant,
            backend,
            want_cuda: resolve_default_want_gpu_from_env(),
            auto_download: false,
            threads: 0,
            idle_timeout_secs,
            max_batch_size,
            max_streams,
            use_cuda_graphs,
            seed: None,
            params: SynthParams::default(),
            overrides: SynthOverrides::default(),
        }
    }
}

/// Options specific to one command, shown by `vieneu <command> --help`.
fn print_command_help(cmd: &str) -> bool {
    let body = match cmd {
        "speak" => r#"vieneu speak [tuỳ chọn]  — Tổng hợp giọng đọc ra tệp WAV
  -t, --text <văn bản>        Văn bản cần đọc
  -f, --file <tệp.txt>        Đọc văn bản từ tệp
  -o, --out <tệp.wav>         Tệp ra (mặc định: output.wav)
  -v, --voice <tên>           Giọng: tên/slug có sẵn, tên OpenAI (alloy, nova…), id giọng clone đã lưu,
                              hoặc đường dẫn hồ sơ .json
  --voice-file <hồ_sơ.json>   Hồ sơ giọng tạo bằng `vieneu clone --save-voice`"#,
        "stream" => r#"vieneu stream [tuỳ chọn]  — Tổng hợp cuốn chiếu (độ trễ thấp)
  -t, --text / -f, --file     Văn bản hoặc tệp văn bản
  -o, --out <tệp.wav>         Tệp ra (mặc định: stream.wav)
  --raw-stdout                Ghi PCM 16-bit mono ra stdout (không ghi tệp trừ khi có -o)
  -v, --voice / --voice-file  Như `vieneu speak --help`"#,
        "clone" => r#"vieneu clone [tuỳ chọn]  — Nhân bản giọng từ tệp mẫu 3.5–5 giây
  -r, --ref <mẫu.wav|mp3|m4a> Tệp giọng mẫu (bắt buộc)
  --id <voice_id>             Lưu vào thư viện voices/<id>.json (dùng lại bằng -v <id>)
  --name <tên>                Tên hiển thị của giọng
  --save-voice <hồ_sơ.json>   Lưu hồ sơ giọng ra tệp rời
  -t, --text / -f, --file     Đọc thử văn bản bằng giọng vừa nhân bản (in điểm SECS)
  -o, --out <tệp.wav>         Tệp ra khi đọc thử (mặc định: cloned.wav)"#,
        "serve" => r#"vieneu serve [tuỳ chọn]  — HTTP API chuẩn OpenAI
  -H, --host <địa chỉ>        Mặc định 127.0.0.1 (0.0.0.0 để mở ra mạng)
  -p, --port <cổng>           Mặc định 8080
  --api-key <khoá>            Bắt buộc header Authorization: Bearer <khoá> (hoặc VIENEU_API_KEY)
  --max-batch-size <1–64>     Kích thước batch động cho Candle v3-Turbo (GPU mặc định: 32, CPU: 1; hoặc VIENEU_MAX_BATCH_SIZE)
  --max-streams <1–64>        Số luồng stream đồng thời trên Candle v3-Turbo (GPU mặc định: 16, CPU: 1; hoặc VIENEU_MAX_STREAMS)
  --no-cuda-graphs            Tắt CUDA Graph capture/replay trên GPU CUDA (hoặc VIENEU_CUDA_GRAPHS=0)
  Tham số tổng hợp (--temp, --seed, --no-denoise…) trở thành mặc định của server."#,
        "worker" => r#"vieneu worker [tuỳ chọn]  — Daemon JSON-lines qua stdin/stdout
  Mỗi dòng stdin là một request JSON; mỗi dòng stdout là một sự kiện JSON. Xem README mục `worker`.
  --threads, --max-batch-size, --max-streams, --no-cuda-graphs, tham số tổng hợp: giá trị mặc định; `options` của từng request ghi đè được."#,
        "download" => r#"vieneu download [tuỳ chọn]  — Tải model từ HuggingFace
  -m, --model <base|q8|nano|enhanced|all>  Gói cần tải (mặc định: base)
  -b, --backend <auto|candle|onnx>         onnx = tải đồ thị ONNX cũ
  --with-clone                Thêm tài nguyên nhân bản giọng (+ ONNX Runtime)
  --ort <auto|cpu|cuda|cuda12|cuda13|none>  Bản ONNX Runtime cần tải
  --hf-repo <owner/repo>      Model fine-tune bất kỳ; --hf-rev <nhánh|commit>
  --hf-endpoint <url>         Mirror HuggingFace (hoặc HF_ENDPOINT)
  --hf-token <token>          Token cho repo gated (hoặc HF_TOKEN)
  --home <thư mục>            Thư mục chứa models/"#,
        "voices" => r#"vieneu voices [tuỳ chọn]  — Liệt kê giọng
  --region <Bắc|Trung|Nam>  --gender <nam|nu>  --style <tu_nhien|tin_tuc|…>   Lọc
  --json                      Xuất JSON
  --delete <voice_id>         Xoá giọng clone đã lưu
  -m, --model nano            Giọng của model nano"#,
        "g2p" => r#"vieneu g2p [tuỳ chọn] <văn bản>  — Chuẩn hoá, chia đoạn ngữ cảnh, phiên âm IPA, token
  -t, --text <văn bản>        Văn bản (hoặc truyền trực tiếp sau lệnh)
  -f, --file <tệp.txt>        Đọc văn bản từ tệp
  --prosody <auto|expressive|off>  Chế độ ngữ cảnh (mặc định: auto)
  --style / --emotion         Xem kế hoạch chia đoạn theo phong cách / cảm xúc [thử nghiệm]
  --max-chars <60–400>        Độ dài tối đa mỗi đoạn"#,
        "info" => "vieneu info [--home <thư mục>]  — Kiểm tra tăng tốc, ONNX Runtime và model đã tải",
        _ => return false,
    };
    println!("{body}\n\nTuỳ chọn chung (--home, --model, --backend, --device, --gpu, --cpu, --threads…): vieneu --help");
    true
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("Thiếu giá trị cho tham số `{flag}`."));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn try_parse_common(
    args: &[String],
    i: &mut usize,
    common: &mut CommonOpts,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--home" => {
            common.home_override = Some(PathBuf::from(next_val(args, i, "--home")?));
            Ok(true)
        }
        "--backend" | "-b" => {
            let raw = next_val(args, i, "--backend")?;
            common.backend = BackendPreference::from_label(raw)?;
            Ok(true)
        }
        "--model" | "-m" => {
            let raw = next_val(args, i, "--model")?;
            common.variant = ModelVariant::from_label(raw)?;
            Ok(true)
        }
        "--checkpoint" => {
            let raw = next_val(args, i, "--checkpoint")?;
            common.variant = ModelVariant::Custom(PathBuf::from(raw));
            Ok(true)
        }
        "--auto-download" => {
            common.auto_download = true;
            Ok(true)
        }
        "--device" => {
            let raw = next_val(args, i, "--device")?;
            common.want_cuda = parse_device_preference_str(raw)?;
            Ok(true)
        }
        "--cpu" => {
            common.want_cuda = false;
            Ok(true)
        }
        "--cuda" | "--gpu" => {
            common.want_cuda = true;
            Ok(true)
        }
        "--threads" => {
            let v: usize = next_val(args, i, "--threads")?
                .parse()
                .map_err(|_| "--threads phải là số nguyên không âm.".to_string())?;
            common.threads = v;
            Ok(true)
        }
        "--idle-timeout" => {
            let v: u64 = next_val(args, i, "--idle-timeout")?
                .parse()
                .map_err(|_| {
                    "--idle-timeout phải là số giây nguyên không âm (mặc định: 20, đặt 0 để không tự unload)."
                        .to_string()
                })?;
            common.idle_timeout_secs = v;
            Ok(true)
        }
        "--max-batch-size" => {
            let raw = next_val(args, i, "--max-batch-size")?;
            common.max_batch_size = Some(parse_batch_limit(raw, "--max-batch-size")?);
            Ok(true)
        }
        "--max-streams" => {
            let raw = next_val(args, i, "--max-streams")?;
            common.max_streams = Some(parse_batch_limit(raw, "--max-streams")?);
            Ok(true)
        }
        "--no-cuda-graphs" => {
            common.use_cuda_graphs = false;
            Ok(true)
        }
        "--no-denoise" => {
            common.overrides.denoise = Some(false);
            common.params = common.overrides.apply(&SynthParams::default());
            Ok(true)
        }
        "--no-ref-codes" => {
            common.overrides.use_ref_codes = Some(false);
            common.params = common.overrides.apply(&SynthParams::default());
            Ok(true)
        }
        flag @ ("--seed" | "--temp" | "--temperature" | "--top-k" | "--top-p" | "--rep-penalty"
        | "--rep-window" | "--max-new-frames" | "--max-chars" | "--babble-retries"
        | "--clone-candidates" | "--steps" | "--cfg" | "--sway" | "--speed" | "--prosody"
        | "--style" | "--emotion" | "--emotion-strength" | "--emotion-ref"
        | "--emotion-ref-weight") => {
            let flag = flag.to_string();
            let raw = next_val(args, i, &flag)?;
            common.overrides.set_from_str(&flag, raw)?;
            common.params = common.overrides.apply(&SynthParams::default());
            common.seed = common.overrides.seed;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn clone_aux_assets_ready(home: &Path, variant: &ModelVariant) -> bool {
    if resolve_onnxruntime_lib(home).is_none() {
        return false;
    }
    let ckpt = variant.resolve_checkpoint_dir(home);
    let dir = if ckpt.is_file() {
        ckpt.parent().map(Path::to_path_buf).unwrap_or(ckpt)
    } else {
        ckpt
    };
    if variant.is_nano_path(home) {
        dir.join("speaker_encoder.onnx").is_file()
            && dir.join("codec_encoder.onnx").is_file()
            && dir.join("reference_encoder.onnx").is_file()
    } else {
        let base_dir = default_base_checkpoint_dir(home);
        (dir.join("speaker_encoder.onnx").is_file()
            || base_dir.join("speaker_encoder.onnx").is_file())
            && (dir.join("denoiser.onnx").is_file() || base_dir.join("denoiser.onnx").is_file())
    }
}

fn ensure_models_if_requested(
    home: &Path,
    common: &CommonOpts,
    need_clone_assets: bool,
) -> Result<(), String> {
    if !common.auto_download {
        return Ok(());
    }
    let model_ready = is_variant_ready(home, &common.variant, common.backend);
    let clone_ready = !need_clone_assets || clone_aux_assets_ready(home, &common.variant);
    if model_ready && clone_ready {
        return Ok(());
    }
    eprintln!(
        "[auto-download] Đang tải model còn thiếu từ HuggingFace vào {} (backend={}{}) ...",
        home.display(),
        common.backend.as_str(),
        if need_clone_assets { ", +clone" } else { "" }
    );
    let opts = DownloadOptions {
        include_enhanced: matches!(common.variant, ModelVariant::Enhanced),
        include_base: matches!(common.variant, ModelVariant::Base),
        include_q8_gguf: matches!(common.variant, ModelVariant::TurboQ8Gguf),
        include_nano: matches!(common.variant, ModelVariant::Nano),
        include_clone_assets: need_clone_assets,
        backend: common.backend,
        ..DownloadOptions::default()
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    rt.block_on(download_models_with_options(home, &opts))?;
    Ok(())
}

fn load_input_text(text_opt: Option<String>, file_opt: Option<PathBuf>) -> Result<String, String> {
    if let Some(t) = text_opt {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    if let Some(p) = file_opt {
        let raw = std::fs::read_to_string(&p)
            .map_err(|e| format!("Không đọc được tệp văn bản {}: {e}", p.display()))?;
        let trimmed = raw.trim_start_matches('\u{feff}').trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Err("Thiếu văn bản đầu vào (truyền `-t \"...\"` hoặc `-f input.txt`).".to_string())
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

struct ResolvedVoice {
    speaker_emb: Vec<f32>,
    ref_codes: Option<Vec<Vec<i64>>>,
    nano_style: Option<Vec<Vec<f32>>>,
    raw_ref_emb: Option<Vec<f32>>,
    is_cloning: bool,
    label: String,
}

fn resolve_voice_inputs(
    home: &Path,
    engine: &VieNeuEngine,
    voice_name: Option<&str>,
    voice_file: Option<&Path>,
) -> Result<ResolvedVoice, String> {
    if let Some(vf) = voice_file {
        let profile = VoiceProfile::load_from_file(vf)?;
        return Ok(ResolvedVoice {
            speaker_emb: profile.speaker_emb,
            ref_codes: profile.codes,
            nano_style: profile.nano_style,
            raw_ref_emb: profile.raw_ref_emb,
            is_cloning: true,
            label: format!("profile:{}", profile.name),
        });
    }
    // OpenAI voice names (`alloy`, `nova`, ...) map to built-in voices, like the HTTP API.
    let voice_name = voice_name.map(|v| vieneu_tts::map_openai_voice_alias(v.trim()));
    if let Some(raw_voice) = voice_name.filter(|s| !s.is_empty()) {
        // 1. Direct path to a `.json` VoiceProfile
        let cand_path = Path::new(raw_voice);
        if raw_voice.ends_with(".json") && cand_path.is_file() {
            let profile = VoiceProfile::load_from_file(cand_path)?;
            return Ok(ResolvedVoice {
                speaker_emb: profile.speaker_emb,
                ref_codes: profile.codes,
                nano_style: profile.nano_style,
                raw_ref_emb: profile.raw_ref_emb,
                is_cloning: true,
                label: format!("profile:{}", profile.name),
            });
        }
        // 2. Saved custom cloned voice inside `<home>/voices/<id>.json`
        if let Some(profile) = server::load_custom_voice_if_exists(home, raw_voice) {
            return Ok(ResolvedVoice {
                speaker_emb: profile.speaker_emb,
                ref_codes: profile.codes,
                nano_style: profile.nano_style,
                raw_ref_emb: profile.raw_ref_emb,
                is_cloning: true,
                label: format!("custom:{raw_voice} ({})", profile.name),
            });
        }
    }
    // 3. Built-in preset voices (33 v3-Turbo or 11 v3-Nano)
    let canonical = engine
        .resolve_preset_canonical_name(voice_name)
        .ok_or_else(|| {
            format!(
                "Không tìm thấy giọng `{}`. Chạy `vieneu voices` để xem giọng có sẵn và giọng clone đã lưu.",
                voice_name.unwrap_or("<mặc định>")
            )
        })?
        .to_string();
    let preset = engine
        .resolve_preset_voice(Some(&canonical))
        .ok_or_else(|| format!("Không nạp được giọng `{canonical}`."))?;
    Ok(ResolvedVoice {
        speaker_emb: preset.speaker_emb.clone(),
        ref_codes: preset.codes.clone(),
        nano_style: preset.nano_style.clone(),
        raw_ref_emb: None,
        is_cloning: false,
        label: canonical,
    })
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("Tham số không hỗ trợ cho `info`: {}", args[i]));
        }
        i += 1;
    }
    let home = resolve_home(common.home_override.as_deref());
    let ort_lib = resolve_onnxruntime_lib(&home);
    let cuda_ok = has_cuda_onnx_provider(&home);
    let ffmpeg = resolve_ffmpeg(&home);
    let dict = resolve_sea_g2p_dict(&home);
    let voices_json = resolve_preset_voices_json(&home);
    let nano_voices_json = resolve_nano_voices_json(&home);
    let enh_dir = default_enhanced_checkpoint_dir(&home);
    let base_dir = default_base_checkpoint_dir(&home);
    let q8_gguf = default_q8_gguf_path(&home);
    let nano_dir = default_nano_checkpoint_dir(&home);
    let codec_dir = default_codec_dir(&home);
    let preclean = preclean_models_dir(&home);

    let voice_count = load_preset_voice_catalog(&home)
        .map(|v| v.len())
        .unwrap_or(0);
    let custom_count = server::list_custom_voices(&home).len();
    let candle_acc = candle_compiled_accelerators().join(" + ");

    println!("VieNeu-TTS-Rust v{}", env!("CARGO_PKG_VERSION"));
    #[cfg(target_os = "macos")]
    if let Some((maj, min)) = vieneu_tts::detect_macos_version() {
        println!(
            "macOS version   : {maj}.{min} (CoreML 14.4+ ABI: {})",
            vieneu_tts::macos_supports_coreml_14_4(Some((maj, min)))
        );
    }
    #[cfg(target_os = "linux")]
    if let Some((maj, min)) = vieneu_tts::detect_linux_glibc_version() {
        println!(
            "Linux glibc     : {maj}.{min} (ORT 1.31.1 ABI: {})",
            vieneu_tts::linux_supports_ort_1_31(Some((maj, min)))
        );
    }
    println!("Home dir        : {}", home.display());
    println!(
        "Default device  : {}",
        if common.want_cuda {
            "GPU (qua --gpu / VIENEU_DEVICE=gpu)"
        } else {
            "CPU (CPU-first mặc định; thêm `--gpu` hoặc `VIENEU_DEVICE=gpu` để bật GPU)"
        }
    );
    let ram_str = detect_system_memory_mb()
        .map(|(tot, avail)| format!("{avail} MB trống / {tot} MB tổng"))
        .unwrap_or_else(|| "không rõ".to_string());
    println!(
        "CPU & RAM       : SIMD={} | Candle threads={} | ORT threads={} | RAM={}",
        host_simd_label(),
        auto_candle_threads(),
        cpu_threads(),
        ram_str
    );
    println!(
        "Default backend : {} | Candle compiled: [{}]",
        common.backend.as_str(),
        candle_acc
    );
    println!(
        "Default model   : {} (đổi bằng --model base|q8|nano|enhanced hoặc VIENEU_MODEL)",
        common.variant.model_repo_id()
    );
    println!(
        "ONNX Runtime    : {}",
        ort_lib
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "chưa cài (không cần cho Candle TTS; chạy `vieneu download --with-clone` nếu cần clone/nano/onnx)".to_string())
    );
    println!("ORT CUDA ready  : {} (CPU threads: {})", cuda_ok, cpu_threads());
    if vieneu_tts::candle_has_compiled_gpu() {
        let cuda_graphs_label = if !cfg!(feature = "cuda") {
            "n/a"
        } else if common.use_cuda_graphs {
            "on"
        } else {
            "off"
        };
        println!(
            "GPU batching    : batch={} | streams={} | CUDA Graphs={} (VIENEU_MAX_BATCH_SIZE / VIENEU_MAX_STREAMS / VIENEU_CUDA_GRAPHS)",
            common
                .max_batch_size
                .unwrap_or(vieneu_tts::DEFAULT_GPU_MAX_BATCH_SIZE),
            common
                .max_streams
                .unwrap_or(vieneu_tts::DEFAULT_GPU_MAX_STREAMS),
            cuda_graphs_label,
        );
    }
    println!(
        "FFmpeg helper   : {}",
        ffmpeg
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "không có (chỉ đọc WAV trực tiếp)".to_string())
    );
    println!(
        "sea_g2p.bin     : {}",
        dict.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "THIẾU (chạy `vieneu download`)".to_string())
    );
    println!(
        "Voices (Turbo)  : {} preset + {} custom cloned ({})",
        voice_count,
        custom_count,
        voices_json
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "THIẾU".to_string())
    );
    println!(
        "Voices (Nano)   : {}",
        nano_voices_json
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "chưa tải (`vieneu download --model nano`)".to_string())
    );
    println!(
        "Model Base      : Candle={}, ONNX={} ({})",
        base_dir.join("update").join("model.safetensors").is_file()
            || base_dir.join("model.safetensors").is_file(),
        base_dir.join("onnx_update").join("vieneu_prefill.onnx").is_file(),
        base_dir.display()
    );
    println!(
        "Model Q8 GGUF   : {} ({})",
        q8_gguf.is_file(),
        q8_gguf.display()
    );
    println!(
        "Model Enhanced  : Candle={}, ONNX={} ({}) [gated]",
        enh_dir.join("update").join("model.safetensors").is_file()
            || enh_dir.join("model.safetensors").is_file(),
        enh_dir.join("onnx_update").join("vieneu_prefill.onnx").is_file(),
        enh_dir.display()
    );
    println!(
        "Model v3-Nano   : {} ({}) [24 kHz CPU]",
        nano_dir.join("vector_estimator.onnx").is_file(),
        nano_dir.display()
    );
    println!(
        "Codec MOSS      : Candle={}, ONNX={} ({})",
        codec_dir.join("model-00001-of-00001.safetensors").is_file()
            || codec_dir.join("model.safetensors").is_file(),
        vieneu_tts::engine::onnx_codec_files_ready(&codec_dir),
        codec_dir.display()
    );
    println!(
        "Preclean (BGM)  : AudioSet={}, Demucs={} ({})",
        preclean.join("audioset").join("onnx").join("model_int8.onnx").is_file(),
        preclean.join("demucs").join("htdemucs_ft_vocals.onnx").is_file(),
        preclean.display()
    );
    Ok(())
}

fn cmd_voices(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut region_filter: Option<String> = None;
    let mut gender_filter: Option<String> = None;
    let mut style_filter: Option<String> = None;
    let mut delete_id: Option<String> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--region" => region_filter = Some(next_val(args, &mut i, "--region")?.to_string()),
            "--gender" => gender_filter = Some(next_val(args, &mut i, "--gender")?.to_string()),
            "--style" => style_filter = Some(next_val(args, &mut i, "--style")?.to_string()),
            "--delete" => delete_id = Some(next_val(args, &mut i, "--delete")?.to_string()),
            "--json" => as_json = true,
            other => return Err(format!("Tham số không hỗ trợ cho `voices`: {other}")),
        }
        i += 1;
    }

    let home = resolve_home(common.home_override.as_deref());
    if let Some(raw_id) = delete_id {
        let id = server::sanitize_voice_id(&raw_id)?;
        let path = server::voices_dir(&home).join(format!("{id}.json"));
        if !path.is_file() {
            return Err(format!("Không tìm thấy giọng clone `{id}` tại {}.", path.display()));
        }
        std::fs::remove_file(&path)
            .map_err(|e| format!("Không xoá được giọng `{id}`: {e}"))?;
        println!("Đã xoá hồ sơ giọng nhân bản `{id}` ({}).", path.display());
        return Ok(());
    }

    let mut catalog = load_preset_voice_catalog_for_variant(&home, &common.variant)?;
    if let Some(ref rf) = region_filter {
        let want = vietnamese_to_slug(rf);
        catalog.retain(|v| vietnamese_to_slug(&v.region) == want);
    }
    if let Some(ref gf) = gender_filter {
        let g = vietnamese_to_slug(gf);
        let norm = match g.as_str() {
            "nam" | "male" | "m" => "male",
            "nu" | "female" | "f" => "female",
            other => other,
        };
        catalog.retain(|v| v.gender.eq_ignore_ascii_case(norm));
    }
    if let Some(ref sf) = style_filter {
        let want = vietnamese_to_slug(sf);
        catalog.retain(|v| vietnamese_to_slug(&v.style) == want);
    }

    let custom = server::list_custom_voices(&home);
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "presets": catalog,
                "custom": custom,
            }))
            .unwrap_or_default()
        );
        return Ok(());
    }

    println!("=== {} GIỌNG TIẾNG VIỆT DỰNG SẴN (Bắc · Trung · Nam) ===", catalog.len());
    for (idx, v) in catalog.iter().enumerate() {
        let star = if v.featured.is_some() { "★ " } else { "  " };
        let def_tag = if v.is_default { " [mặc định]" } else { "" };
        let alias_str = if v.aliases.is_empty() {
            String::new()
        } else {
            format!(" | aliases: {}", v.aliases.join(", "))
        };
        println!(
            "  {:>2}. {}{:<16} (slug: {:<15}) | {}{}{}",
            idx + 1,
            star,
            v.name,
            v.id,
            v.description,
            def_tag,
            alias_str
        );
    }

    println!("\n=== {} GIỌNG NHÂN BẢN ĐÃ LƯU ({}) ===", custom.len(), server::voices_dir(&home).display());
    if custom.is_empty() {
        println!("  (Chưa có giọng nhân bản nào. Tạo bằng: vieneu clone --ref sample.wav --id my_voice --name \"Giọng Tôi\")");
    } else {
        for (idx, item) in custom.iter().enumerate() {
            let id = item.get("id").and_then(Value::as_str).unwrap_or("?");
            let name = item.get("name").and_then(Value::as_str).unwrap_or("?");
            let frames = item.get("code_frames").and_then(Value::as_u64).unwrap_or(0);
            let model = item.get("model").and_then(Value::as_str).unwrap_or("");
            println!("  {:>2}. {:<18} | tên: {:<18} | {} frames | {}", idx + 1, id, name, frames, model);
        }
    }
    Ok(())
}

fn cmd_g2p(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_parts: Vec<String> = Vec::new();
    let mut file_opt: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_parts.push(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            other if other.starts_with('-') => {
                return Err(format!("Tham số không hỗ trợ cho `g2p`: {other}"));
            }
            other => text_parts.push(other.to_string()),
        }
        i += 1;
    }
    let joined = text_parts.join(" ").trim().to_string();
    let text = if !joined.is_empty() {
        joined
    } else if file_opt.is_some() {
        load_input_text(None, file_opt)?
    } else {
        return Err("Cần truyền văn bản cho lệnh `g2p`, ví dụ: vieneu g2p \"Xin chào!\" hoặc `vieneu g2p -f input.txt`.".to_string());
    };
    let home = resolve_home(common.home_override.as_deref());
    let dict = resolve_sea_g2p_dict(&home)
        .ok_or_else(|| "Không tìm thấy models/sea_g2p.bin (chạy `vieneu download`).".to_string())?;
    let g2p = SeaG2pPipeline::open(&dict)?;
    // Same rule as the engine: v3-Nano (stock or a custom Nano folder) does not steer.
    let steer_emotions = !common.variant.is_nano_path(&home);
    let planned = vieneu_tts::plan_prosody_chunks(
        &g2p,
        &text,
        common.params.max_chars,
        [1.0, 0.0, 0.0],
        common.params.prosody_mode,
        common.params.style_override,
        common.params.emotion_override,
        steer_emotions.then_some(common.params.emotion_strength),
    );
    let ckpt = common.variant.resolve_checkpoint_dir(&home);
    let tok = [
        ckpt.join("update").join("tokenizer.json"),
        ckpt.join("onnx_update").join("tokenizer.json"),
        ckpt.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .and_then(|p| VieNeuTokenizer::from_file(&p).ok());

    println!("Input : {text}");
    println!(
        "Prosody: {} | Chunks: {}",
        common.params.prosody_mode.as_str(),
        planned.len()
    );
    for (idx, chunk) in planned.iter().enumerate() {
        let ph = phonemize_text_with_emotions(&g2p, &chunk.text);
        let syl = syllable_count(&ph);
        let cap = max_expected_frames(&ph);
        println!(
            "\n[Chunk #{}] ctx={} | emotion={} | steer={:.1} | style=[{:.2},{:.2},{:.2}] | varispeed={:.3}x | tempo={:.2}x | dTemp={:+.2} | ac={} | gap={:.2}s",
            idx + 1,
            chunk.context_label,
            chunk.emotion.as_str(),
            if steer_emotions {
                vieneu_tts::emotion_steer::effective_dose(chunk.emotion, common.params.emotion_strength)
            } else {
                0.0
            },
            chunk.style_weights[0],
            chunk.style_weights[1],
            chunk.style_weights[2],
            chunk.varispeed,
            chunk.tempo_mul,
            chunk.temp_delta,
            chunk.acoustic.as_str(),
            chunk.post_gap_secs,
        );
        println!("  Normalized : {}", chunk.text);
        println!("  Phonemes   : {ph}");
        println!("  Syllables  : {syl} | Frame cap: {cap}");
        if let Some(ref tokenizer) = tok {
            let ids = tokenizer.encode(&ph);
            println!("  Token IDs  : {} tokens -> {:?}", ids.len(), ids);
        }
    }
    Ok(())
}

fn cmd_speak(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut voice_opt: Option<String> = None;
    let mut voice_file_opt: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "-v" | "--voice" => voice_opt = Some(next_val(args, &mut i, "--voice")?.to_string()),
            "--voice-file" => {
                voice_file_opt = Some(PathBuf::from(next_val(args, &mut i, "--voice-file")?))
            }
            other => return Err(format!("Tham số không hỗ trợ cho `speak`: {other}")),
        }
        i += 1;
    }

    let text = load_input_text(text_opt, file_opt)?;
    let out_path = out_opt.unwrap_or_else(|| PathBuf::from("output.wav"));
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common, false)?;

    let t_load = Instant::now();
    let mut engine = VieNeuEngine::load_variant_with_backend(
        &home,
        &common.variant,
        common.backend,
        common.threads,
        common.want_cuda,
    )?;
    apply_engine_batch_config(&mut engine, &common);
    let load_ms = t_load.elapsed().as_millis();
    let sr = engine.sample_rate();

    let voice =
        resolve_voice_inputs(&home, &engine, voice_opt.as_deref(), voice_file_opt.as_deref())?;

    let mut rng = make_rng(common.seed);
    let t_synth = Instant::now();
    let mut wav = engine.infer_text_with_voice_and_ref(
        &text,
        &voice.speaker_emb,
        voice.ref_codes.as_deref(),
        voice.nano_style.as_deref(),
        voice.raw_ref_emb.as_deref(),
        &common.params,
        voice.is_cloning,
        &mut rng,
    )?;
    let synth_ms = t_synth.elapsed().as_millis();
    vieneu_tts::prof::report();
    normalize_peak(&mut wav);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
        }
    }
    write_wav_pcm16_mono(&out_path, &wav, sr)?;

    let dur_s = wav.len() as f64 / sr as f64;
    let rtf = if dur_s > 0.0 {
        (synth_ms as f64 / 1000.0) / dur_s
    } else {
        0.0
    };
    let display_voice = match common.params.emotion_ref.as_deref() {
        Some(er) => format!("{} [emotion-ref={er}]", voice.label),
        None => voice.label,
    };
    println!(
        "Hoàn tất -> {} | {:.2}s audio @ {} Hz | load={} ms | synth={} ms | RTF={:.3} | {} | {} | voice={}",
        out_path.display(),
        dur_s,
        sr,
        load_ms,
        synth_ms,
        rtf,
        engine.backend_label,
        engine.model_name(),
        display_voice
    );
    Ok(())
}

fn cmd_stream(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut raw_stdout = false;
    let mut voice_opt: Option<String> = None;
    let mut voice_file_opt: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "--raw-stdout" => raw_stdout = true,
            "-v" | "--voice" => voice_opt = Some(next_val(args, &mut i, "--voice")?.to_string()),
            "--voice-file" => {
                voice_file_opt = Some(PathBuf::from(next_val(args, &mut i, "--voice-file")?))
            }
            other => return Err(format!("Tham số không hỗ trợ cho `stream`: {other}")),
        }
        i += 1;
    }

    let text = load_input_text(text_opt, file_opt)?;
    if out_opt.is_none() && !raw_stdout {
        out_opt = Some(PathBuf::from("stream.wav"));
    }
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common, false)?;

    let t_load = Instant::now();
    let mut engine = VieNeuEngine::load_variant_with_backend(
        &home,
        &common.variant,
        common.backend,
        common.threads,
        common.want_cuda,
    )?;
    apply_engine_batch_config(&mut engine, &common);
    let load_ms = t_load.elapsed().as_millis();
    let sr = engine.sample_rate();

    let voice =
        resolve_voice_inputs(&home, &engine, voice_opt.as_deref(), voice_file_opt.as_deref())?;

    let mut rng = make_rng(common.seed);
    let t_synth = Instant::now();
    let mut first_ms: Option<u128> = None;
    let mut chunks_emitted = 0usize;
    let mut all_samples: Vec<f32> = Vec::new();
    let stdout = io::stdout();

    engine.infer_stream_text_with_voice(
        &text,
        &voice.speaker_emb,
        voice.ref_codes.as_deref(),
        voice.nano_style.as_deref(),
        &common.params,
        &mut rng,
        |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            if first_ms.is_none() {
                first_ms = Some(t_synth.elapsed().as_millis());
            }
            chunks_emitted += 1;
            if raw_stdout {
                let mut pcm = Vec::with_capacity(chunk.len() * 2);
                for &s in chunk {
                    let q = (s.clamp(-0.98, 0.98) * 32767.0).clamp(-32768.0, 32767.0) as i16;
                    pcm.extend_from_slice(&q.to_le_bytes());
                }
                let mut lock = stdout.lock();
                lock.write_all(&pcm).map_err(|e| format!("stdout write error: {e}"))?;
                lock.flush().map_err(|e| format!("stdout flush error: {e}"))?;
            }
            all_samples.extend_from_slice(chunk);
            Ok(())
        },
    )?;

    let synth_ms = t_synth.elapsed().as_millis();
    if let Some(ref out_path) = out_opt {
        normalize_peak(&mut all_samples);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
            }
        }
        write_wav_pcm16_mono(out_path, &all_samples, sr)?;
    }

    let dur_s = all_samples.len() as f64 / sr as f64;
    let rtf = if dur_s > 0.0 {
        (synth_ms as f64 / 1000.0) / dur_s
    } else {
        0.0
    };
    let display_voice = match common.params.emotion_ref.as_deref() {
        Some(er) => format!("{} [emotion-ref={er}]", voice.label),
        None => voice.label,
    };
    let summary = format!(
        "Stream xong | {:.2}s audio ({} chunks) | load={} ms | first_audio={} ms | total={} ms | RTF={:.3} | {} | {} | voice={}",
        dur_s,
        chunks_emitted,
        load_ms,
        first_ms.unwrap_or(0),
        synth_ms,
        rtf,
        engine.backend_label,
        engine.model_name(),
        display_voice
    );
    if raw_stdout {
        eprintln!("{summary}");
    } else if let Some(ref out_path) = out_opt {
        println!("{summary} -> {}", out_path.display());
    } else {
        println!("{summary}");
    }
    Ok(())
}

fn cmd_clone(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut ref_opt: Option<PathBuf> = None;
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut save_voice_opt: Option<PathBuf> = None;
    let mut save_id_opt: Option<String> = None;
    let mut name_opt: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--ref" | "-r" => ref_opt = Some(PathBuf::from(next_val(args, &mut i, "--ref")?)),
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "--save-voice" => {
                save_voice_opt = Some(PathBuf::from(next_val(args, &mut i, "--save-voice")?))
            }
            "--id" | "--save-id" => {
                save_id_opt = Some(next_val(args, &mut i, "--id")?.to_string())
            }
            "--name" => name_opt = Some(next_val(args, &mut i, "--name")?.to_string()),
            other => return Err(format!("Tham số không hỗ trợ cho `clone`: {other}")),
        }
        i += 1;
    }

    let ref_path = ref_opt
        .ok_or_else(|| "Thiếu tệp giọng mẫu `--ref <sample.wav|mp3|m4a>`.".to_string())?;
    let has_text = text_opt.is_some() || file_opt.is_some();
    if !has_text && save_voice_opt.is_none() && save_id_opt.is_none() {
        return Err(
            "Cần truyền `-t \"...\"` (để tổng hợp), `--id <voice_id>` (lưu vào thư viện voices/) và/hoặc `--save-voice profile.json`."
                .to_string(),
        );
    }

    let validated_id = match save_id_opt {
        Some(raw) => Some(server::sanitize_voice_id(&raw)?),
        None => None,
    };

    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common, true)?;

    let t_load = Instant::now();
    let mut engine = VieNeuEngine::load_variant_with_backend(
        &home,
        &common.variant,
        common.backend,
        common.threads,
        common.want_cuda,
    )?;
    apply_engine_batch_config(&mut engine, &common);
    let load_ms = t_load.elapsed().as_millis();
    let sr = engine.sample_rate();

    let profile_name = name_opt.unwrap_or_else(|| {
        validated_id.clone().unwrap_or_else(|| {
            ref_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("cloned")
                .to_string()
        })
    });

    let t_enroll = Instant::now();
    let profile = engine.enroll_voice_profile(
        &ref_path,
        &profile_name,
        common.params.denoise,
        common.params.use_ref_codes,
    )?;
    let enroll_ms = t_enroll.elapsed().as_millis();

    if let Some(ref vid) = validated_id {
        let lib_path = server::voices_dir(&home).join(format!("{vid}.json"));
        profile.save_to_file(&lib_path)?;
        println!(
            "Đã lưu vào thư viện giọng `{vid}` -> {} (emb={}d, codes={} frames, enroll={} ms) — dùng ngay qua `-v {vid}` hoặc HTTP API!",
            lib_path.display(),
            profile.speaker_emb.len(),
            profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
            enroll_ms
        );
    }

    if let Some(ref save_path) = save_voice_opt {
        profile.save_to_file(save_path)?;
        println!(
            "Đã lưu hồ sơ giọng `{}` -> {} (emb={}d, codes={} frames, enroll={} ms)",
            profile.name,
            save_path.display(),
            profile.speaker_emb.len(),
            profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
            enroll_ms
        );
    }

    if has_text {
        let text = load_input_text(text_opt, file_opt)?;
        let out_path = out_opt.unwrap_or_else(|| PathBuf::from("cloned.wav"));
        let mut rng = make_rng(common.seed);
        let t_synth = Instant::now();
        let mut wav = engine.infer_text_with_voice_and_ref(
            &text,
            &profile.speaker_emb,
            profile.codes.as_deref(),
            profile.nano_style.as_deref(),
            profile.raw_ref_emb.as_deref(),
            &common.params,
            true,
            &mut rng,
        )?;
        let synth_ms = t_synth.elapsed().as_millis();
        normalize_peak(&mut wav);

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
            }
        }
        write_wav_pcm16_mono(&out_path, &wav, sr)?;

        let secs = engine
            .measure_similarity_to_emb(&wav, sr, profile.rerank_emb())
            .unwrap_or(0.0);
        let dur_s = wav.len() as f64 / sr as f64;
        let rtf = if dur_s > 0.0 {
            (synth_ms as f64 / 1000.0) / dur_s
        } else {
            0.0
        };
        println!(
            "Clone xong -> {} | {:.2}s audio | SECS={:.3} | load={} ms | enroll={} ms | synth={} ms | RTF={:.3} | {} | {}",
            out_path.display(),
            dur_s,
            secs,
            load_ms,
            enroll_ms,
            synth_ms,
            rtf,
            engine.backend_label,
            engine.model_name()
        );
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut api_key = std::env::var("VIENEU_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" | "-H" => host = next_val(args, &mut i, "--host")?.to_string(),
            "--port" | "-p" => {
                port = next_val(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "--port phải là số từ 1 đến 65535.".to_string())?;
            }
            "--api-key" => {
                let k = next_val(args, &mut i, "--api-key")?.trim().to_string();
                api_key = if k.is_empty() { None } else { Some(k) };
            }
            other => return Err(format!("Tham số không hỗ trợ cho `serve`: {other}")),
        }
        i += 1;
    }

    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common, false)?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    rt.block_on(server::run_http_server(server::ServerConfig {
        home,
        host,
        port,
        variant: common.variant,
        backend: common.backend,
        want_cuda: common.want_cuda,
        threads: common.threads,
        api_key,
        idle_timeout_secs: common.idle_timeout_secs,
        max_batch_size: common.max_batch_size,
        max_streams: common.max_streams,
        use_cuda_graphs: common.use_cuda_graphs,
        defaults: common.overrides,
    }))
}

fn cmd_worker(args: &[String]) -> Result<i32, String> {
    let mut common = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("Tham số không hỗ trợ cho `worker`: {}", args[i]));
        }
        i += 1;
    }
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common, false)?;
    Ok(vieneu_tts::run_worker_stdio_with_config(
        &home,
        vieneu_tts::WorkerOptions {
            variant: common.variant,
            backend: common.backend,
            want_cuda: common.want_cuda,
            idle_timeout_secs: common.idle_timeout_secs,
            threads: common.threads,
            defaults: common.overrides,
            max_batch_size: common.max_batch_size,
            max_streams: common.max_streams,
            use_cuda_graphs: common.use_cuda_graphs,
        },
    ))
}

fn parse_download_args(
    args: &[String],
    env_model: Option<&str>,
    env_backend: Option<&str>,
) -> Result<(Option<PathBuf>, DownloadOptions), String> {
    let mut home_override: Option<PathBuf> = None;
    let mut target = env_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "base".to_string());
    let mut explicit_model_flag = false;
    let mut opts = DownloadOptions::default();
    if let Some(raw_backend) = env_backend.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(b) = BackendPreference::from_label(raw_backend) {
            opts.backend = b;
        }
    }

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--home" => home_override = Some(PathBuf::from(next_val(args, &mut i, "--home")?)),
            "--backend" | "-b" => {
                opts.backend =
                    BackendPreference::from_label(next_val(args, &mut i, "--backend")?)?;
            }
            "--model" | "-m" => {
                target = next_val(args, &mut i, "--model")?.to_ascii_lowercase();
                explicit_model_flag = true;
            }
            "--with-clone" => opts.include_clone_assets = true,
            "--hf-repo" => {
                opts.custom_hf_repo = Some(next_val(args, &mut i, "--hf-repo")?.to_string())
            }
            "--hf-rev" => {
                opts.custom_hf_rev = Some(next_val(args, &mut i, "--hf-rev")?.to_string())
            }
            "--hf-endpoint" => {
                opts.hf_endpoint = next_val(args, &mut i, "--hf-endpoint")?
                    .trim_end_matches('/')
                    .to_string()
            }
            "--hf-token" => {
                opts.hf_token = Some(next_val(args, &mut i, "--hf-token")?.to_string())
            }
            "--ort" => {
                opts.ort_flavor = OrtDownloadFlavor::from_label(next_val(args, &mut i, "--ort")?)?;
                opts.explicit_ort_requested = opts.ort_flavor != OrtDownloadFlavor::None;
            }
            other => return Err(format!("Tham số không hỗ trợ cho `download`: {other}")),
        }
        i += 1;
    }
    if opts.custom_hf_repo.is_some() {
        opts.include_enhanced = false;
        opts.include_base = false;
        opts.include_q8_gguf = false;
        opts.include_nano = false;
    } else {
        match target.as_str() {
            "base" | "original" | "default" | "turbo" | "v3-turbo" => {
                opts.include_base = true;
                opts.include_enhanced = false;
                opts.include_q8_gguf = false;
                opts.include_nano = false;
            }
            "q8" | "gguf" | "q8_0" | "turbo-q8" | "v3-turbo-q8" => {
                opts.include_base = false;
                opts.include_enhanced = false;
                opts.include_q8_gguf = true;
                opts.include_nano = false;
            }
            "nano" | "v3-nano" | "v3nano" => {
                opts.include_base = false;
                opts.include_enhanced = false;
                opts.include_q8_gguf = false;
                opts.include_nano = true;
            }
            "enhanced" => {
                opts.include_enhanced = true;
                opts.include_base = false;
                opts.include_q8_gguf = false;
                opts.include_nano = false;
            }
            "all" | "both" => {
                opts.include_enhanced = true;
                opts.include_base = true;
                opts.include_q8_gguf = false;
                opts.include_nano = false;
            }
            _ if !explicit_model_flag => {
                // `VIENEU_MODEL` pointed to a custom local directory/file; fall back to `base`.
                opts.include_base = true;
                opts.include_enhanced = false;
                opts.include_q8_gguf = false;
                opts.include_nano = false;
            }
            _ => {
                return Err(
                    "Giá trị `--model` cho `download` phải là `base` [mặc định], `q8` [GGUF ~186 MB], `nano` [24 kHz siêu nhẹ], `enhanced` [cần Accept + HF_TOKEN] hoặc `all`."
                        .to_string(),
                );
            }
        }
    }
    Ok((home_override, opts))
}

fn cmd_download(args: &[String]) -> Result<(), String> {
    let env_model = std::env::var("VIENEU_MODEL").ok();
    let env_backend = std::env::var("VIENEU_BACKEND").ok();
    let (home_override, opts) =
        parse_download_args(args, env_model.as_deref(), env_backend.as_deref())?;
    let home = resolve_home(home_override.as_deref());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    let manifest = rt.block_on(download_models_with_options(&home, &opts))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).unwrap_or_default()
    );
    Ok(())
}

fn main() -> ExitCode {
    // Accept `--threads=N` as well as `--threads N`.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .flat_map(|a| match a.strip_prefix("--threads=") {
            Some(v) => vec!["--threads".to_string(), v.to_string()],
            None => vec![a],
        })
        .collect();
    // Size Candle's thread pools before any thread exists (see `configure_candle_threads`).
    let threads_arg = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    configure_candle_threads(threads_arg);
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    if rest.iter().any(|a| a == "-h" || a == "--help") && print_command_help(cmd) {
        return ExitCode::SUCCESS;
    }
    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "-V" | "--version" | "version" => {
            println!("VieNeu-TTS-Rust v{}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "serve" => finish(cmd_serve(rest)),
        "info" => finish(cmd_info(rest)),
        "voices" => finish(cmd_voices(rest)),
        "g2p" => finish(cmd_g2p(rest)),
        "speak" => finish(cmd_speak(rest)),
        "stream" => finish(cmd_stream(rest)),
        "clone" => finish(cmd_clone(rest)),
        "worker" => match cmd_worker(rest) {
            Ok(0) => ExitCode::SUCCESS,
            Ok(_) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("[lỗi] {e}");
                ExitCode::FAILURE
            }
        },
        "download" => finish(cmd_download(rest)),
        other => {
            eprintln!("[lỗi] Không nhận diện được lệnh `{other}`. Chạy `vieneu --help` để xem hướng dẫn.");
            ExitCode::FAILURE
        }
    }
}

fn finish(res: Result<(), String>) -> ExitCode {
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[lỗi] {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn test_idle_timeout_default_custom_zero_and_invalid() {
        let mut opts = CommonOpts::default();
        if std::env::var("VIENEU_IDLE_TIMEOUT").is_err()
            && std::env::var("VIENEU_IDLE_TIMEOUT_SECS").is_err()
        {
            assert_eq!(opts.idle_timeout_secs, 20);
        }

        let args_custom: Vec<String> = vec!["--idle-timeout".into(), "45".into()];
        let mut i = 0;
        assert!(try_parse_common(&args_custom, &mut i, &mut opts).unwrap());
        assert_eq!(opts.idle_timeout_secs, 45);

        let args_zero: Vec<String> = vec!["--idle-timeout".into(), "0".into()];
        let mut i = 0;
        assert!(try_parse_common(&args_zero, &mut i, &mut opts).unwrap());
        assert_eq!(opts.idle_timeout_secs, 0);

        for bad in ["-1", "abc"] {
            let args_bad: Vec<String> = vec!["--idle-timeout".into(), bad.into()];
            let mut i = 0;
            assert!(try_parse_common(&args_bad, &mut i, &mut opts).is_err());
        }
    }

    #[test]
    fn test_cpu_first_default_and_device_flags() {
        let mut opts = CommonOpts::default();
        if std::env::var("VIENEU_DEVICE").is_err() {
            assert!(!opts.want_cuda, "CPU-first default must not request GPU");
        }

        let gpu_args: Vec<String> = vec!["--gpu".into()];
        let mut i = 0;
        assert!(try_parse_common(&gpu_args, &mut i, &mut opts).unwrap());
        assert!(opts.want_cuda);

        let cpu_args: Vec<String> = vec!["--cpu".into()];
        let mut i = 0;
        assert!(try_parse_common(&cpu_args, &mut i, &mut opts).unwrap());
        assert!(!opts.want_cuda);

        let dev_gpu: Vec<String> = vec!["--device".into(), "gpu".into()];
        let mut i = 0;
        assert!(try_parse_common(&dev_gpu, &mut i, &mut opts).unwrap());
        assert!(opts.want_cuda);

        let dev_cpu: Vec<String> = vec!["--device".into(), "cpu".into()];
        let mut i = 0;
        assert!(try_parse_common(&dev_cpu, &mut i, &mut opts).unwrap());
        assert!(!opts.want_cuda);

        let dev_bad: Vec<String> = vec!["--device".into(), "npu".into()];
        let mut i = 0;
        assert!(try_parse_common(&dev_bad, &mut i, &mut opts).is_err());
    }

    #[test]
    fn test_download_respects_env_model_and_backend() {
        let (_, opts_env) = parse_download_args(&[], Some("q8"), Some("onnx")).unwrap();
        assert!(opts_env.include_q8_gguf);
        assert!(!opts_env.include_base);
        assert_eq!(opts_env.backend, BackendPreference::Onnx);

        let cli_args: Vec<String> = vec!["--model".into(), "nano".into(), "--backend".into(), "auto".into()];
        let (_, opts_cli) = parse_download_args(&cli_args, Some("q8"), Some("onnx")).unwrap();
        assert!(opts_cli.include_nano);
        assert!(!opts_cli.include_q8_gguf);
        assert_eq!(opts_cli.backend, BackendPreference::Auto);

        // Local custom path in VIENEU_MODEL falls back cleanly to `base` instead of failing.
        let (_, opts_path) = parse_download_args(&[], Some("./models/my-finetune"), None).unwrap();
        assert!(opts_path.include_base);
    }

    #[test]
    fn test_prosody_default_is_auto_and_all_cli_emotion_flags() {
        use vieneu_tts::{ProsodyMode, SpanEmotion, StyleChoice};

        let mut opts = CommonOpts::default();
        assert_eq!(opts.params.prosody_mode, ProsodyMode::Auto, "default prosody must be auto");
        assert_eq!(opts.params.style_override, StyleChoice::Auto);
        assert_eq!(opts.params.emotion_override, SpanEmotion::Neutral);
        assert_eq!(opts.params.emotion_ref, None);

        for (flag, val, check) in [
            ("--prosody", "auto", "auto"),
            ("--prosody", "expressive", "expressive"),
            ("--prosody", "off", "off"),
        ] {
            let args: Vec<String> = vec![flag.into(), val.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.params.prosody_mode.as_str(), check);
        }

        for (val, expected) in [
            ("auto", StyleChoice::Auto),
            ("tu_nhien", StyleChoice::TuNhien),
            ("tin_tuc", StyleChoice::TinTuc),
            ("doc_truyen", StyleChoice::DocTruyen),
        ] {
            let args: Vec<String> = vec!["--style".into(), val.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.params.style_override, expected);
        }

        for (val, expected) in [
            ("neutral", SpanEmotion::Neutral),
            ("vui", SpanEmotion::Happy),
            ("buon", SpanEmotion::Sad),
            ("thi_tham", SpanEmotion::Whisper),
            ("ke_chuyen", SpanEmotion::Story),
            ("kinh_di", SpanEmotion::Horror),
            ("trang_trong", SpanEmotion::Serious),
            ("gap_gap", SpanEmotion::Urgent),
            ("gian", SpanEmotion::Angry),
        ] {
            let args: Vec<String> = vec!["--emotion".into(), val.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.params.emotion_override, expected);
        }

        let er_set: Vec<String> = vec!["--emotion-ref".into(), "thien_tam_duc".into()];
        let mut i = 0;
        assert!(try_parse_common(&er_set, &mut i, &mut opts).unwrap());
        assert_eq!(opts.params.emotion_ref.as_deref(), Some("thien_tam_duc"));

        for (flag, val) in [("--emotion-strength", "1.5"), ("--emotion-ref-weight", "0.6")] {
            let args: Vec<String> = vec![flag.into(), val.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
        }
        assert!((opts.params.emotion_strength - 1.5).abs() < 1e-6);
        assert_eq!(opts.params.emotion_ref_weight, Some(0.6));

        let er_clear: Vec<String> = vec!["--emotion-ref".into(), "none".into()];
        let mut i = 0;
        assert!(try_parse_common(&er_clear, &mut i, &mut opts).unwrap());
        assert_eq!(opts.params.emotion_ref, None);

        for bad in [
            vec!["--prosody".into(), "unknown".into()],
            vec!["--style".into(), "unknown".into()],
            vec!["--emotion".into(), "unknown".into()],
        ] {
            let mut i = 0;
            assert!(try_parse_common(&bad, &mut i, &mut opts).is_err());
        }
    }

    #[test]
    fn test_clone_candidates_cli_flag_default_clamping_and_invalid() {
        let mut opts = CommonOpts::default();
        assert_eq!(opts.params.clone_candidates, 4);

        for (raw, expected) in [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("0", 1), ("10", 4)] {
            let args: Vec<String> = vec!["--clone-candidates".into(), raw.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.params.clone_candidates, expected);
        }

        for bad in ["-1", "abc"] {
            let args: Vec<String> = vec!["--clone-candidates".into(), bad.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).is_err());
        }
    }

    #[test]
    fn test_batch_stream_and_cuda_graph_flags() {
        let mut opts = CommonOpts::default();
        if std::env::var("VIENEU_MAX_BATCH_SIZE").is_err() {
            assert_eq!(opts.max_batch_size, None);
        }
        if std::env::var("VIENEU_MAX_STREAMS").is_err() {
            assert_eq!(opts.max_streams, None);
        }
        if std::env::var("VIENEU_CUDA_GRAPHS").is_err() {
            assert!(opts.use_cuda_graphs);
        }

        for (flag, raw, expected) in [
            ("--max-batch-size", "1", 1),
            ("--max-batch-size", "32", 32),
            ("--max-batch-size", "128", 64),
        ] {
            let args: Vec<String> = vec![flag.into(), raw.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.max_batch_size, Some(expected));
        }

        for (flag, raw, expected) in [
            ("--max-streams", "1", 1),
            ("--max-streams", "16", 16),
            ("--max-streams", "99", 64),
        ] {
            let args: Vec<String> = vec![flag.into(), raw.into()];
            let mut i = 0;
            assert!(try_parse_common(&args, &mut i, &mut opts).unwrap());
            assert_eq!(opts.max_streams, Some(expected));
        }

        for flag in ["--max-batch-size", "--max-streams"] {
            for bad in ["0", "-1", "abc"] {
                let args: Vec<String> = vec![flag.into(), bad.into()];
                let mut i = 0;
                assert!(try_parse_common(&args, &mut i, &mut opts).is_err());
            }
        }

        let no_graphs: Vec<String> = vec!["--no-cuda-graphs".into()];
        let mut i = 0;
        assert!(try_parse_common(&no_graphs, &mut i, &mut opts).unwrap());
        assert!(!opts.use_cuda_graphs);
    }
}
