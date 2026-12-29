//! `mipple` command-line tool.

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use mipple::bench::{self, BenchConfig};
use mipple::gpu::Gpu;
use mipple::hdr::{self, HdrSurface};
use mipple::pipeline::{self, EncodeOptions, NormalLayout, Role};
use mipple::{EntropyMode, Format, RdoParams, Surface, astc, dds, ktx2, metrics, synth};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "mipple",
    version,
    about = "Rate-distortion optimized GPU texture encoder (BC1/BC3/BC4/BC5/BC6H/BC7, ETC2/EAC, ASTC, Basis Universal UASTC/ETC1S → KTX2)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Encode an image to a KTX2 file (DDS for BC formats, .astc for ASTC; by extension), or
    /// several images to KTX2 files in a directory.
    Encode(EncodeArgs),
    /// Decode one mip level of a KTX2, DDS or .astc file to PNG (BC6H also to Radiance .hdr, by
    /// extension).
    Decode {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Mip level to decode.
        #[arg(long, default_value_t = 0)]
        level: usize,
        /// Normal map: reconstruct Z (blue) for BC5, and for ASTC, UASTC and ETC1S read the `rrrg`
        /// layout of `--role normal` and astcenc's `-normal` (X from green, Y from alpha) back to X and
        /// Y in red and green with Z in blue.
        #[arg(long)]
        normal: bool,
        #[command(flatten)]
        astc: AstcDecodeArgs,
    },
    /// Print a KTX2 file's header, levels and key/value data (or an .astc file's header).
    Info { input: PathBuf },
    /// Compare two images (PSNR, SSIM, optional normal-map angular error).
    Compare {
        a: PathBuf,
        b: PathBuf,
        /// Also report normal-map angular error.
        #[arg(long)]
        normal: bool,
    },
    /// Benchmark size vs quality across a corpus and a lambda sweep.
    Bench(BenchArgs),
    /// Fast regression check: encode a small fixed corpus and compare with a stored baseline.
    /// Exits non-zero on a regression.
    Check(CheckArgs),
    /// Score any encoder's output (KTX2, DDS or .astc, top level) against its source image,
    /// with the same metrics and back-end compressors as `bench`. BC6H is scored in linear light:
    /// multi-exposure PSNR (the psnr column) and log2 RMSE (an extra last column).
    Score {
        source: PathBuf,
        encoded: PathBuf,
        /// Also report normal-map angular error.
        #[arg(long)]
        normal: bool,
        #[arg(long, default_value_t = 19)]
        zstd_level: i32,
        #[arg(long, default_value_t = 9)]
        deflate_level: u32,
        /// Label for the CSV row (e.g. "bc7enc_rdo z=1").
        #[arg(long)]
        label: Option<String>,
        /// Encode time to record in the CSV row.
        #[arg(long)]
        secs: Option<f64>,
        /// Print one CSV row: label,image,format,width,height,psnr,ssim,normal_deg,raw,zstd,deflate,zstd_bpt,deflate_bpt,secs
        /// (with --normal, lit PSNR as an extra last column)
        #[arg(long)]
        csv: bool,
        #[command(flatten)]
        astc: AstcDecodeArgs,
    },
    /// Write the procedural test-image set.
    Synth {
        #[arg(short, long, default_value = "test-images/synthetic")]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        size: u32,
    },
    /// Report the GPU mipple would use and which formats it can encode there.
    Gpu,
}

/// How to read an .astc file, whose header does not record the decode mode.
#[derive(Args, Clone, Copy)]
struct AstcDecodeArgs {
    /// Decode .astc input as linear (UNORM) rather than sRGB, the mode `encode` targets for color
    /// textures. Ignored for KTX2 and DDS, which record it.
    #[arg(long)]
    astc_linear: bool,
}

#[derive(Args, Clone)]
struct RdoArgs {
    /// LZ window the rate model searches, in bytes [default: 16384 for BC7 and UASTC, 8192 for BC1/BC3/ETC2,
    /// 3072 for BC5/EAC RG11, 2048 for BC4/EAC R11].
    #[arg(long)]
    window: Option<usize>,
    /// Previous blocks to try copying from (also capped by --window) [default: 128 for BC4/BC5
    /// and 8 for BC7 with the localized search, 256 otherwise].
    #[arg(long)]
    max_back: Option<usize>,
    /// Nearest previous blocks to also try partial byte-span copies from [default: 8 for BC1/BC4,
    /// 0 otherwise].
    #[arg(long)]
    span_back: Option<usize>,
    /// Previous blocks whose single fields are tried in the chosen block after the search
    /// (0 disables) [default: 256 for BC1/BC3/BC4, ETC2 RGBA and EAC, 64 for BC7, 0 for BC5
    /// and ETC2 RGB]. For ASTC and UASTC, how far back earlier heads are re-weighted and earlier weights
    /// refitted [default: 256, for UASTC 64].
    #[arg(long)]
    refine_back: Option<usize>,
    /// Beyond --max-back, earlier blocks whose endpoints are tried re-indexed, each distinct pair
    /// once (BC7 also tries whole-block copies; 0 disables; capped by --window except for
    /// BC4/BC5) [default: 1024 for BC1/BC4/BC5/BC7, 0 otherwise].
    #[arg(long)]
    far_back: Option<usize>,
    /// Localized search: beyond --max-back, earlier blocks of the chunk picked by the learned
    /// ranker for the full search (0 disables) [default: 16 for BC5, 8 for BC7, 32 for BC4, 0 otherwise;
    /// BC4/BC5/BC7 only].
    #[arg(long)]
    local: Option<usize>,
    /// BC7 localized search: how many blocks back the ranker's prefilter scans [default: 512].
    #[arg(long)]
    local_reach: Option<usize>,
    /// BC7 localized search: blocks each prefilter key passes to the ranker [default: 8].
    #[arg(long)]
    local_m: Option<usize>,
    /// Bytes per independently optimized chunk (the unit of parallelism; matches are not
    /// searched across chunks) [default: 65536 for BC7 and UASTC, 16384 otherwise].
    #[arg(long)]
    chunk_bytes: Option<usize>,
    /// Deferred decision: when a block's runner-up scores within this fraction of its best, the
    /// next block is searched after each and the better pair kept (0 disables) [default: 0.15 for
    /// BC7, 0.3 otherwise].
    #[arg(long)]
    defer: Option<f32>,
    /// Distortion multiplier for flat blocks (protects gradients).
    #[arg(long, default_value_t = 4.0)]
    smooth_scale: f32,
    /// Channel standard deviation at which a block gets half the extra weight; flatter blocks
    /// approach --smooth-scale, busier ones 1.
    #[arg(long, alias = "smooth-max-std", default_value_t = 12.0)]
    smooth_std: f32,
    /// Measure smoothness over the four 8x8 windows containing each block (the windows SSIM
    /// uses), with this standard deviation at half weight, instead of over the block alone with
    /// --smooth-std (0 uses the block alone).
    #[arg(long, default_value_t = 16.0)]
    smooth_window_std: f32,
    /// Extra weight on each candidate's luma error (Rec. 709), which SSIM measures, on top of
    /// its RGB error: higher trades PSNR for SSIM at the same size (0 disables) [default: 0.25
    /// for BC7, 0 for other formats, normal maps and --role mask].
    #[arg(long)]
    luma_weight: Option<f32>,
    /// Hash-chain depth of the rate model's match finder.
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=16))]
    chain_depth: u8,
    /// Reject candidates whose RMS error exceeds this multiple of the base encoding's.
    #[arg(long, default_value_t = 10.0)]
    max_rms_ratio: f32,
    /// ... but always allow this RMS error per channel.
    #[arg(long, default_value_t = 3.0)]
    min_rms: f32,
    /// Normal maps stored as X and Y (BC5, EAC RG11, ASTC, UASTC, ETC1S): how strongly each block's error is weighted by
    /// how far it moves the reconstructed unit normal (1 = first-order normal error, 0 = plain XY
    /// error).
    #[arg(long, default_value_t = 4.0)]
    normal_weight: f32,
}

impl RdoArgs {
    fn params(&self, lambda: f32) -> RdoParams {
        RdoParams {
            lambda,
            window: self.window,
            max_back: self.max_back,
            span_back: self.span_back,
            refine_back: self.refine_back,
            far_back: self.far_back,
            local_k: self.local,
            local_reach: self.local_reach,
            local_m: self.local_m,
            chunk_bytes: self.chunk_bytes,
            defer: self.defer,
            smooth_scale: self.smooth_scale,
            smooth_std: self.smooth_std,
            smooth_window_std: self.smooth_window_std,
            luma_weight: self.luma_weight,
            max_rms_ratio: self.max_rms_ratio,
            min_rms: self.min_rms,
            chain_depth: self.chain_depth as usize,
            normal_weight: self.normal_weight,
            ..RdoParams::default()
        }
    }
}

#[derive(Args)]
struct EncodeArgs {
    /// Input image(s). Several are encoded together, their RDO chunks sharing the threads (the same
    /// files as encoding each alone), into KTX2 files named after them in the --output directory.
    #[arg(required = true)]
    input: Vec<PathBuf>,
    /// Output file, or with several inputs the directory for their KTX2 files.
    #[arg(short, long)]
    output: PathBuf,
    #[arg(short, long, value_enum, default_value_t = Format::Bc7)]
    format: Format,
    /// Encoder effort, 0 (fastest) to 9 (best); 5 is balanced.
    #[arg(short, long, default_value_t = mipple::format::DEFAULT_EFFORT, value_parser = clap::value_parser!(u8).range(0..=9))]
    effort: u8,
    /// RDO lambda; 0 disables RDO. Try 0.5 – 4. Default 0, except for ASTC, which gets a light
    /// pass looking one block back (`--max-back 1 --refine-back 1` unless given) at 0.03 (4x4),
    /// 0.3 (6x6), 0.5 (8x8), 2 (10x8), 3.5 (10x10), 4.5 (12x10) or 6 (12x12), other footprints
    /// between by texel count. An explicit λ for ASTC searches 256 blocks back unless limited;
    /// with `--max-back 1 --refine-back 1` it runs the light pass at that λ.
    #[arg(short, long)]
    lambda: Option<f32>,
    /// Treat the input as linear data (default for BC4/BC5; for BC6H, 8-bit input as linear 0-1
    /// instead of sRGB).
    #[arg(long, conflicts_with = "srgb")]
    linear: bool,
    /// Treat the input as sRGB color (default for BC1/BC3/BC7, ETC2, ASTC, UASTC and ETC1S). For ASTC this is
    /// also the decode mode the blocks are encoded for.
    #[arg(long)]
    srgb: bool,
    /// What the texture holds. albedo: colour (sRGB for colour formats, alpha as transparency
    /// where the format keeps it); normal: a tangent-space normal map (linear, renormalized mips, Z
    /// reconstructed for BC5 and EAC RG11, whose RDO weighs errors by how far they move the unit
    /// normal); mask: linear data channels (roughness, AO, packed masks; alpha as data). --linear
    /// and --srgb override the role's color space.
    #[arg(long, value_enum, default_value_t = Role::Albedo)]
    role: Role,
    /// What ASTC, UASTC and ETC1S store of a normal map. xy: X in red, green and blue and Y in alpha,
    /// for a shader that works out Z, which is much closer to the source; xyz: all three as they are,
    /// for loaders that expect that, such as glTF's (three.js, Babylon.js).
    #[arg(long, value_enum, default_value_t = NormalLayout::Xy)]
    normal_layout: NormalLayout,
    /// Same as --role normal.
    #[arg(long, conflicts_with = "role")]
    normal: bool,
    /// Only encode the top level (always, for an .astc output).
    #[arg(long)]
    no_mips: bool,
    /// What alpha means. transparency: the colour under alpha 0 is bled from the visible colour
    /// around it (no dark mip fringes) and costs no bits; data: an independent channel; auto:
    /// transparency for BC3, BC7, ETC2 RGBA8, ASTC, UASTC and ETC1S colour textures.
    #[arg(long, value_enum, default_value_t = mipple::alpha::AlphaMode::Auto)]
    alpha: mipple::alpha::AlphaMode,
    /// Alpha-test cutoff (0-1) whose coverage every mip keeps, for cutouts (foliage, fences)
    /// that would otherwise thin out at a distance.
    #[arg(long, value_parser = parse_unit)]
    alpha_cutoff: Option<f32>,
    /// Zstd level for KTX2 supercompression; 0 stores raw blocks.
    #[arg(long, default_value_t = 19)]
    zstd: i32,
    /// Tuning only: ASTC search settings replacing every effort's (see `astc::encode::set_tune`).
    #[arg(long, hide = true)]
    astc_tune: Option<String>,
    /// Entropy-reduced BC7 base encoding (bc7enc `-e` style): off, on, or auto (on when λ ≥ 1).
    #[arg(long, value_enum, default_value_t = EntropyMode::default())]
    entropy: EntropyMode,
    /// Lossless field split of the blocks before Zstd (BC7Prep-style; 4-8% smaller without RDO).
    /// Not standard KTX2: readers must undo it (mipple's does, flagged by the `mipple.prep` key).
    #[arg(long, value_enum, default_value_t = mipple::ktx2::PrepMode::Off)]
    prep: mipple::ktx2::PrepMode,
    /// Base-encode on the CPU only. By default the GPU encodes the formats where its encoder is
    /// faster (see `mipple gpu`); both write the same blocks.
    #[arg(long, conflicts_with = "gpu")]
    cpu: bool,
    /// Base-encode on the GPU for every format it has an encoder for, even where the CPU is faster.
    #[arg(long)]
    gpu: bool,
    #[command(flatten)]
    rdo: RdoArgs,
}

#[derive(Args)]
struct BenchArgs {
    /// Image files or directories (searched recursively for PNG/JPEG/TGA).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(short, long, value_enum, value_delimiter = ',', default_values_t = [Format::Bc7])]
    formats: Vec<Format>,
    #[arg(short, long, value_delimiter = ',', default_values_t = [0.0f32, 0.5, 1.0, 2.0, 4.0])]
    lambdas: Vec<f32>,
    #[arg(short, long, default_value_t = mipple::format::DEFAULT_EFFORT, value_parser = clap::value_parser!(u8).range(0..=9))]
    effort: u8,
    #[arg(long, default_value_t = 19)]
    zstd_level: i32,
    #[arg(long, default_value_t = 9)]
    deflate_level: u32,
    /// Write every row as CSV.
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Write the per-format summary as Markdown.
    #[arg(long)]
    markdown: Option<PathBuf>,
    /// Entropy-reduced BC7 base encoding (bc7enc `-e` style): off, on, or auto (on when λ ≥ 1).
    #[arg(long, value_enum, default_value_t = EntropyMode::default())]
    entropy: EntropyMode,
    #[command(flatten)]
    rdo: RdoArgs,
}

#[derive(Args)]
struct CheckArgs {
    /// Use the first --limit images of this directory instead of the built-in synthetic set.
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// Images to take from --corpus.
    #[arg(long, default_value_t = 4)]
    limit: usize,
    /// Synthetic image size in pixels.
    #[arg(long, default_value_t = mipple::check::DEFAULT_SIZE)]
    size: u32,
    /// Baseline CSV [default: bench-results/check-baseline.csv, or check-baseline-<dir>.csv with --corpus].
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Write this run as the new baseline instead of comparing.
    #[arg(long)]
    update_baseline: bool,
    #[arg(short, long, value_enum, value_delimiter = ',', default_values_t = Format::ALL)]
    formats: Vec<Format>,
    #[arg(short, long, value_delimiter = ',', default_values_t = mipple::check::DEFAULT_LAMBDAS)]
    lambdas: Vec<f32>,
    #[arg(short, long, default_value_t = mipple::format::DEFAULT_EFFORT, value_parser = clap::value_parser!(u8).range(0..=9))]
    effort: u8,
    /// Fail if a format's BD-rate (Zstd) vs the baseline exceeds this many percent.
    #[arg(long, default_value_t = 1.0)]
    max_bd_rate: f64,
    /// Fail if pooled PSNR at λ=0 drops more than this (dB).
    #[arg(long, default_value_t = 0.10)]
    max_psnr_drop: f64,
    /// Fail if Zstd size at λ=0 grows more than this many percent.
    #[arg(long, default_value_t = 1.0)]
    max_size_growth: f64,
    /// Fail if any single image's PSNR at λ=0 drops more than this (dB).
    #[arg(long, default_value_t = 0.5)]
    max_image_psnr_drop: f64,
    /// Fail if total encode time exceeds this multiple of the baseline (off by default).
    #[arg(long)]
    max_slowdown: Option<f64>,
    /// Entropy-reduced BC7 base encoding (bc7enc `-e` style): off, on, or auto (on when λ ≥ 1).
    #[arg(long, value_enum, default_value_t = EntropyMode::default())]
    entropy: EntropyMode,
    #[command(flatten)]
    rdo: RdoArgs,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Encode(a) => encode(a),
        Cmd::Decode {
            input,
            output,
            level,
            normal,
            astc,
        } => {
            let tex = load_encoded(&input, astc, normal)?;
            if level >= tex.levels.len() {
                bail!("level {level} out of range (file has {})", tex.levels.len());
            }
            let float_out = has_ext(&output, "hdr") || has_ext(&output, "pfm");
            if float_out {
                if !tex.format.is_bc6h() {
                    bail!("only BC6H decodes to .hdr or .pfm; use .png for {}", tex.format);
                }
                if tex.format.is_signed() && has_ext(&output, "hdr") {
                    bail!("Radiance .hdr holds no negative values; write .pfm for {}", tex.format);
                }
                pipeline::decode_level_hdr(&tex, level).save(&output)?;
            } else {
                pipeline::decode_level(&tex, level, normal).save_png(&output)?;
            }
            println!(
                "wrote {} ({}x{}, {})",
                output.display(),
                tex.levels[level].width,
                tex.levels[level].height,
                tex.format
            );
            Ok(())
        }
        Cmd::Info { input } => {
            let bytes = std::fs::read(&input)?;
            if bytes.starts_with(&ASTC_MAGIC) {
                let f = astc::file::read(&bytes)?;
                println!(
                    "{}: {}x{}, ASTC {}x{} footprint ({}), 1 level, {} block bytes (the decode mode is not recorded)",
                    input.display(),
                    f.width,
                    f.height,
                    f.bw,
                    f.bh,
                    astc_format(f.bw, f.bh).map_or("not a footprint mipple encodes".into(), |f| f.to_string()),
                    f.blocks.len()
                );
                return Ok(());
            }
            let h = ktx2::read_header(&bytes)?;
            let fmt = h.format().map_or_else(
                || "unsupported".into(),
                |(f, s)| format!("{f}{}", if s { " sRGB" } else { "" }),
            );
            println!(
                "{}: {}x{}, vkFormat {} ({fmt}), {} level(s), supercompression {}",
                input.display(),
                h.width,
                h.height,
                h.vk_format,
                h.level_count,
                match h.scheme {
                    0 => "none",
                    1 => "BasisLZ",
                    2 => "zstd",
                    _ => "other",
                }
            );
            for (i, (off, len, ulen)) in h.levels.iter().enumerate() {
                println!("  level {i}: offset {off}, {len} bytes ({ulen} uncompressed)");
            }
            for (k, v) in &h.key_values {
                println!("  {k} = {v}");
            }
            println!("  file size {} bytes", bytes.len());
            Ok(())
        }
        Cmd::Compare { a, b, normal } => {
            let (sa, sb) = (Surface::load(&a)?, Surface::load(&b)?);
            if (sa.width, sa.height) != (sb.width, sb.height) {
                bail!(
                    "size mismatch: {}x{} vs {}x{}",
                    sa.width,
                    sa.height,
                    sb.width,
                    sb.height
                );
            }
            let pc = |c: usize| metrics::psnr(&sa, &sb, &[c]);
            println!("PSNR RGB  {:.3} dB", metrics::psnr(&sa, &sb, &[0, 1, 2]));
            println!(
                "PSNR R/G/B/A  {:.3} / {:.3} / {:.3} / {:.3} dB",
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
            println!("PSNR luma {:.3} dB", metrics::luma_psnr(&sa, &sb));
            println!("SSIM luma {:.5}", metrics::ssim_luma(&sa, &sb));
            if normal {
                println!("Normal angular error {:.3}°", metrics::normal_angle_error_deg(&sa, &sb));
                println!("Normal lit PSNR {:.3} dB", metrics::normal_lit_psnr(&sa, &sb));
            }
            Ok(())
        }
        Cmd::Bench(a) => run_bench(a),
        Cmd::Check(a) => run_check(a),
        Cmd::Score {
            source,
            encoded,
            normal,
            zstd_level,
            deflate_level,
            label,
            secs,
            csv,
            astc,
        } => {
            let tex = load_encoded(&encoded, astc, normal)?;
            if tex.format.is_bc6h() {
                return score_hdr(&source, &encoded, &tex, zstd_level, deflate_level, label, secs, csv);
            }
            let src = Surface::load(&source)?;
            let s = bench::score(&src, &tex, normal, zstd_level, deflate_level)?;
            if csv {
                println!(
                    "{},{},{},{},{},{:.4},{:.5},{},{},{},{},{:.4},{:.4},{}{}",
                    label.unwrap_or_default(),
                    source.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
                    tex.format,
                    tex.width,
                    tex.height,
                    s.psnr,
                    s.ssim,
                    s.normal_deg.map(|d| format!("{d:.4}")).unwrap_or_default(),
                    s.raw_bytes,
                    s.zstd_bytes,
                    s.deflate_bytes,
                    s.zstd_bpt,
                    s.deflate_bpt,
                    secs.map(|t| format!("{t:.6}")).unwrap_or_default(),
                    s.lit_db.map(|d| format!(",{d:.4}")).unwrap_or_default(),
                );
            } else {
                println!("{} vs {}: {}", encoded.display(), source.display(), tex.format);
                println!("  PSNR {:.3} dB, SSIM {:.5}", s.psnr, s.ssim);
                if let Some(d) = s.normal_deg {
                    println!("  normal angular error {d:.3}°");
                }
                if let Some(d) = s.lit_db {
                    println!("  normal lit PSNR {d:.3} dB");
                }
                println!(
                    "  raw {} bytes, zstd-{} {} bytes ({:.3} bpt), deflate-{} {} bytes ({:.3} bpt)",
                    s.raw_bytes, zstd_level, s.zstd_bytes, s.zstd_bpt, deflate_level, s.deflate_bytes, s.deflate_bpt
                );
            }
            Ok(())
        }
        Cmd::Synth { output, size } => {
            for p in synth::write_all(&output, size)? {
                println!("wrote {}", p.display());
            }
            Ok(())
        }
        Cmd::Gpu => {
            if !Gpu::built() {
                println!("GPU backend not built (cargo build --release --features gpu)");
                return Ok(());
            }
            let Some(gpu) = Gpu::shared() else {
                println!("no usable GPU adapter: every format encodes on the CPU");
                return Ok(());
            };
            let i = gpu.info();
            println!(
                "{} ({}, {}{})",
                i.name,
                i.backend,
                i.device_type,
                if i.driver.is_empty() {
                    String::new()
                } else {
                    format!(", {}", i.driver)
                }
            );
            println!("  compute shaders: {}", if i.compute { "yes" } else { "no" });
            println!("  BC texture sampling: {}", if i.bc_textures { "yes" } else { "no" });
            for f in Format::ALL {
                println!(
                    "  {f}: {}{}",
                    if !gpu.encodes(f) {
                        "CPU (no GPU encoder yet)"
                    } else if Gpu::preferred(f, mipple::BlockOpts::default()) {
                        "GPU"
                    } else {
                        "CPU by default (faster); GPU encoder with --gpu"
                    },
                    if gpu.encodes(f) && !Gpu::has_kernel(f, mipple::BlockOpts::from(9u8)) {
                        format!(" ({})", Gpu::kernel_scope(f))
                    } else {
                        String::new()
                    }
                );
            }
            Ok(())
        }
    }
}

/// The first bytes of an .astc file (its magic number, little-endian).
const ASTC_MAGIC: [u8; 4] = 0x5CA1_AB13u32.to_le_bytes();

/// The ASTC format with this block footprint, if mipple has one.
fn astc_format(bw: u32, bh: u32) -> Option<Format> {
    Format::ALL
        .into_iter()
        .find(|f| f.is_astc() && f.block_dims() == (bw, bh))
}

/// Whether `path` has the extension `ext` (any case).
fn has_ext(path: &std::path::Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Loads a KTX2, DDS or .astc file, detected by its magic bytes. An .astc file is one level, read
/// in the decode mode `astc` picks (its header does not record one). ASTC that does not say how it
/// is laid out is `rrrg` if it is a `normal` map.
fn load_encoded(path: &std::path::Path, astc: AstcDecodeArgs, normal: bool) -> Result<mipple::EncodedTexture> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut tex = read_encoded(path, &bytes, astc)?;
    if normal && tex.format.is_astc() && tex.swizzle.is_none() {
        tex.swizzle = Some(pipeline::NORMAL_SWIZZLE.to_owned());
    }
    Ok(tex)
}

fn read_encoded(path: &std::path::Path, bytes: &[u8], astc: AstcDecodeArgs) -> Result<mipple::EncodedTexture> {
    if bytes.starts_with(b"DDS ") {
        dds::read(bytes)
    } else if bytes.starts_with(&ASTC_MAGIC) {
        let f = astc::file::read(bytes)?;
        let Some(format) = astc_format(f.bw, f.bh) else {
            bail!(
                "{}: ASTC {}x{} blocks are not a 2D LDR footprint",
                path.display(),
                f.bw,
                f.bh
            );
        };
        Ok(mipple::EncodedTexture {
            format,
            srgb: !astc.astc_linear,
            width: f.width,
            height: f.height,
            levels: vec![pipeline::Level {
                width: f.width,
                height: f.height,
                data: f.blocks,
            }],
            swizzle: None,
        })
    } else {
        ktx2::read(bytes)
    }
}

/// A number in 0-1 (`--alpha-cutoff`).
fn parse_unit(s: &str) -> std::result::Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if (0.0..=1.0).contains(&v) => Ok(v),
        _ => Err(format!("expected a number from 0 to 1, got {s}")),
    }
}

/// `score` for BC6H: linear-light metrics against the source as BC6H can store it.
#[expect(clippy::too_many_arguments, reason = "the Score subcommand's fields")]
fn score_hdr(
    source: &std::path::Path,
    encoded: &std::path::Path,
    tex: &mipple::EncodedTexture,
    zstd_level: i32,
    deflate_level: u32,
    label: Option<String>,
    secs: Option<f64>,
    csv: bool,
) -> Result<()> {
    let signed = tex.format.is_signed();
    let src = HdrSurface::load_as(source, false, signed)?.representable_as(signed);
    if (tex.width, tex.height) != (src.width, src.height) {
        bail!(
            "size mismatch: encoded {}x{}, source {}x{}",
            tex.width,
            tex.height,
            src.width,
            src.height
        );
    }
    let dec = pipeline::decode_level_hdr(tex, 0);
    let stops = hdr::exposure_range(&src);
    let (mpsnr, lrmse) = (hdr::mpsnr(&src, &dec, stops), hdr::log_rmse(&src, &dec));
    let data = &tex.levels[0].data;
    let zstd_bytes = zstd::bulk::compress(data, zstd_level)?.len();
    let deflate_bytes = bench::deflate_len(data, deflate_level)?;
    let texels = f64::from(tex.width) * f64::from(tex.height);
    let (zbpt, dbpt) = (zstd_bytes as f64 * 8.0 / texels, deflate_bytes as f64 * 8.0 / texels);
    if csv {
        println!(
            "{},{},{},{},{},{:.4},,,{},{},{},{:.4},{:.4},{},{:.5}",
            label.unwrap_or_default(),
            source.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
            tex.format,
            tex.width,
            tex.height,
            mpsnr,
            data.len(),
            zstd_bytes,
            deflate_bytes,
            zbpt,
            dbpt,
            secs.map(|t| format!("{t:.6}")).unwrap_or_default(),
            lrmse,
        );
    } else {
        println!("{} vs {}: {}", encoded.display(), source.display(), tex.format);
        println!(
            "  mPSNR {mpsnr:.3} dB (stops {} to {}), log2 RMSE {lrmse:.5}",
            stops.0, stops.1
        );
        println!(
            "  raw {} bytes, zstd-{zstd_level} {zstd_bytes} bytes ({zbpt:.3} bpt), deflate-{deflate_level} \
             {deflate_bytes} bytes ({dbpt:.3} bpt)",
            data.len()
        );
    }
    Ok(())
}

/// `encode -f bc6h` / `bc6h-sf16`: float input (Radiance `.hdr` or `.pfm`; 8-bit images decoded
/// from sRGB unless `--linear`, or for `bc6h-sf16` stored as `(2u - 255) / 255`).
fn encode_bc6h(a: &EncodeArgs) -> Result<()> {
    let signed = a.format.is_signed();
    let [input] = &a.input[..] else {
        bail!("BC6H encodes one input at a time");
    };
    let src = HdrSurface::load_as(input, a.linear, signed)?;
    let mut opts = EncodeOptions::new(a.format);
    opts.effort = a.effort;
    opts.mips = !a.no_mips;
    opts.rdo = a.rdo.params(a.lambda.unwrap_or(0.0));
    opts.rdo.verify_zstd_level = (a.zstd > 0).then_some(a.zstd);
    rayon::broadcast(|_| ());
    let t = Instant::now();
    let (tex, report) = pipeline::encode_hdr(&src, &opts);
    let encode_secs = t.elapsed().as_secs_f64();
    let is_dds = a.output.extension().is_some_and(|e| e.eq_ignore_ascii_case("dds"));
    let zstd = (a.zstd > 0).then_some(a.zstd);
    let sc_params = format!(
        "--format {} --effort {} --lambda {} --zstd {}",
        a.format, a.effort, opts.rdo.lambda, a.zstd
    );
    let bytes = if is_dds {
        dds::write(&tex)?
    } else {
        ktx2::write(&tex, zstd, Some(&sc_params), a.prep)?
    };
    std::fs::write(&a.output, &bytes).with_context(|| format!("writing {}", a.output.display()))?;
    let raw: usize = tex.levels.iter().map(|l| l.data.len()).sum();
    let texels: f64 = tex
        .levels
        .iter()
        .map(|l| f64::from(l.width) * f64::from(l.height))
        .sum();
    let (rep, dec) = (src.representable_as(signed), pipeline::decode_level_hdr(&tex, 0));
    let stops = hdr::exposure_range(&rep);
    println!(
        "{} -> {}: {}x{} {}, {} level(s)",
        input.display(),
        a.output.display(),
        tex.width,
        tex.height,
        tex.format,
        tex.levels.len()
    );
    println!(
        "  blocks {raw} bytes, file {} bytes ({:.3} bits/texel incl. mips)",
        bytes.len(),
        bytes.len() as f64 * 8.0 / texels
    );
    println!(
        "  level 0 mPSNR {:.2} dB (stops {} to {}), log2 RMSE {:.4}",
        hdr::mpsnr(&rep, &dec, stops),
        stops.0,
        stops.1,
        hdr::log_rmse(&rep, &dec)
    );
    if opts.rdo.enabled() {
        println!(
            "  rdo: {} of {} blocks changed, {} chunk(s) reverted, est. {:.0} -> {:.0} bits",
            report.rdo.changed,
            report.rdo.blocks,
            report.rdo.reverted_chunks,
            report.rdo.est_bits_before,
            report.rdo.est_bits_after
        );
    }
    println!(
        "  time: base {:.6}s, rdo {:.6}s, encode {encode_secs:.6}s, total {:.6}s (CPU)",
        report.base_secs,
        report.rdo_secs,
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn encode(a: EncodeArgs) -> Result<()> {
    if let Some(t) = &a.astc_tune {
        mipple::astc::encode::set_tune(t).map_err(anyhow::Error::msg)?;
    }
    if a.format.is_bc6h() {
        return encode_bc6h(&a);
    }
    let outputs: Vec<PathBuf> = if let [_] = &a.input[..] {
        vec![a.output.clone()]
    } else {
        std::fs::create_dir_all(&a.output).with_context(|| format!("creating {}", a.output.display()))?;
        let outs: Vec<PathBuf> = a
            .input
            .iter()
            .map(|i| a.output.join(i.file_stem().unwrap_or_default()).with_extension("ktx2"))
            .collect();
        if let Some(dup) = (1..outs.len()).find(|&k| outs[..k].contains(&outs[k])) {
            bail!("two inputs would both write {}", outs[dup].display());
        }
        outs
    };
    let is_dds = has_ext(&outputs[0], "dds");
    let is_astc_file = has_ext(&outputs[0], "astc");
    if is_dds && !dds::supports(a.format) {
        bail!(
            "DDS has no {} format (it carries BC formats only, not ETC2, EAC, ASTC or Basis Universal); write KTX2 instead",
            a.format
        );
    }
    if is_astc_file && !a.format.is_astc() {
        bail!(
            "an .astc file holds ASTC blocks, not {}: pick an ASTC --format (astc-4x4 ... astc-12x12), or write KTX2",
            a.format
        );
    }
    if is_astc_file && !a.no_mips {
        eprintln!("note: an .astc file holds one level; encoding the top level only (--no-mips)");
    }
    if is_astc_file && a.prep != mipple::ktx2::PrepMode::Off {
        eprintln!("note: --prep applies to KTX2 only; the .astc file stores plain blocks");
    }
    let mut opts = EncodeOptions::new(a.format);
    opts.effort = a.effort;
    opts.entropy = a.entropy;
    let role = if a.normal { Role::Normal } else { a.role };
    opts = opts.with_role(role);
    opts.normal_layout = a.normal_layout;
    if a.linear {
        opts.srgb = false;
    } else if a.srgb {
        opts.srgb = true;
    }
    opts.mips = !a.no_mips && !is_astc_file;
    opts.alpha = a.alpha;
    opts.alpha_cutoff = a.alpha_cutoff;
    opts.gpu = if a.cpu {
        mipple::GpuMode::Off
    } else if a.gpu {
        mipple::GpuMode::On
    } else {
        mipple::GpuMode::Auto
    };
    opts.rdo = match a.lambda {
        // `--max-back 1 --refine-back 1` with a λ: the light pass at that λ.
        Some(lambda) if a.rdo.max_back == Some(1) && a.rdo.refine_back == Some(1) => RdoParams {
            lambda,
            ..a.rdo.params(lambda).light_astc(a.format, a.effort)
        },
        Some(lambda) => a.rdo.params(lambda),
        None => a.rdo.params(0.0).light_astc(a.format, a.effort),
    };
    if role == Role::Mask {
        // Data channels: their luma means nothing.
        opts.rdo.luma_weight.get_or_insert(0.0);
    }
    opts.rdo.verify_zstd_level = (a.zstd > 0).then_some(a.zstd);

    let surfaces = a.input.iter().map(|i| Surface::load(i)).collect::<Result<Vec<_>>>()?;
    // Start rayon's worker threads before timing, as a long-running host application would.
    rayon::broadcast(|_| ());
    let t = Instant::now();
    let items: Vec<(&Surface, &EncodeOptions)> = surfaces.iter().map(|s| (s, &opts)).collect();
    let encoded = pipeline::encode_batch(&items);
    let encode_secs = t.elapsed().as_secs_f64();
    for (((input, output), surface), (tex, report)) in a.input.iter().zip(&outputs).zip(&surfaces).zip(encoded) {
        write_encoded(&a, &opts, input, output, surface, &tex, &report, encode_secs, t)?;
    }
    if a.input.len() > 1 {
        println!(
            "{} textures: encode {encode_secs:.6}s, total {:.6}s",
            a.input.len(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Writes one texture of [`encode`] and prints its report.
#[expect(clippy::too_many_arguments, reason = "the pieces of one encode's report")]
fn write_encoded(
    a: &EncodeArgs,
    opts: &EncodeOptions,
    input: &std::path::Path,
    output: &std::path::Path,
    surface: &Surface,
    tex: &mipple::EncodedTexture,
    report: &pipeline::EncodeReport,
    encode_secs: f64,
    t: Instant,
) -> Result<()> {
    let is_dds = has_ext(output, "dds");
    let is_astc_file = has_ext(output, "astc");
    let zstd = (a.zstd > 0).then_some(a.zstd);
    let sc_params = if a.format == Format::Etc1s {
        format!(
            "--format {} --effort {} --lambda {}",
            a.format, a.effort, opts.rdo.lambda
        )
    } else if a.format.is_astc() {
        // No entropy reduction.
        format!(
            "--format {} --effort {} --lambda {} --window {} --zstd {}",
            a.format,
            a.effort,
            opts.rdo.lambda,
            opts.rdo.window_for(a.format),
            a.zstd
        )
    } else {
        format!(
            "--format {} --effort {} --lambda {} --entropy {} --window {} --zstd {}",
            a.format,
            a.effort,
            opts.rdo.lambda,
            format!("{:?}", a.entropy).to_lowercase(),
            opts.rdo.window_for(a.format),
            a.zstd
        )
    };
    let bytes = if is_dds {
        dds::write(tex)?
    } else if is_astc_file {
        let (bw, bh) = tex.format.block_dims();
        astc::file::write(&astc::file::AstcFile {
            bw,
            bh,
            width: tex.width,
            height: tex.height,
            blocks: tex.levels[0].data.clone(),
        })
    } else {
        ktx2::write(tex, zstd, Some(&sc_params), a.prep)?
    };
    std::fs::write(output, &bytes).with_context(|| format!("writing {}", output.display()))?;

    let raw: usize = tex.levels.iter().map(|l| l.data.len()).sum();
    let dec = pipeline::decode_level(tex, 0, opts.normal_map);
    // Such a normal map keeps only X and Y (decoded back to red and green, Z reconstructed).
    let channels = if opts.block_opts().luma_alpha {
        vec![0, 1]
    } else {
        a.format.metric_channels(surface.has_alpha())
    };
    let texels: f64 = tex.levels.iter().map(|l| l.width as f64 * l.height as f64).sum();
    println!(
        "{} -> {}: {}x{} {}{}, {} level(s)",
        input.display(),
        output.display(),
        tex.width,
        tex.height,
        tex.format,
        if tex.srgb { " sRGB" } else { "" },
        tex.levels.len()
    );
    println!(
        "  blocks {} bytes, file {} bytes ({:.3} bits/texel incl. mips)",
        raw,
        bytes.len(),
        bytes.len() as f64 * 8.0 / texels
    );
    if is_astc_file {
        println!(
            "  the .astc header does not record the decode mode: these blocks are for {} decoding{}",
            if tex.srgb { "sRGB" } else { "linear (UNORM)" },
            if tex.srgb {
                ""
            } else {
                " (mipple decode/score --astc-linear)"
            }
        );
    }
    println!(
        "  level 0 PSNR {:.2} dB{}",
        metrics::psnr(surface, &dec, &channels),
        if opts.normal_map {
            format!(
                ", normal error {:.2}°, lit PSNR {:.2} dB",
                metrics::normal_angle_error_deg(surface, &dec),
                metrics::normal_lit_psnr(surface, &dec)
            )
        } else {
            String::new()
        }
    );
    if a.format == Format::Etc1s {
        println!("  ETC1S λ={} (a higher λ makes a smaller file)", opts.rdo.lambda);
    } else if opts.rdo.enabled() {
        let r = &report.rdo;
        println!(
            "  RDO λ={}: {:.1}% of blocks changed, model estimate {:.0} -> {:.0} bits",
            opts.rdo.lambda,
            100.0 * r.changed as f64 / r.blocks.max(1) as f64,
            r.est_bits_before,
            r.est_bits_after
        );
    }
    match &report.gpu {
        Some(name) => println!("  base encode: GPU ({name})"),
        None if a.cpu => println!("  base encode: CPU (--cpu)"),
        None if !Gpu::built() => println!("  base encode: CPU (built without the gpu feature)"),
        None if !Gpu::has_encoder(a.format) => println!("  base encode: CPU (no GPU {} encoder yet)", a.format),
        None if !Gpu::has_kernel(a.format, opts.block_opts()) => {
            println!(
                "  base encode: CPU (the GPU {} encoder covers {})",
                a.format,
                Gpu::kernel_scope(a.format)
            );
        }
        None if a.format == Format::Bc7 && report.rdo_secs > 0.0 => {
            println!("  base encode: CPU (BC7 RDO starts from CPU-only bases)");
        }
        None if !a.gpu && !Gpu::preferred(a.format, opts.block_opts()) => {
            println!(
                "  base encode: CPU (faster than the GPU {} encoder; --gpu forces it)",
                a.format
            );
        }
        None => println!("  base encode: CPU (no usable GPU)"),
    }
    println!(
        "  time: base {:.6}s, rdo {:.6}s, encode {:.6}s, total {:.6}s",
        report.base_secs,
        report.rdo_secs,
        encode_secs,
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_bench(a: BenchArgs) -> Result<()> {
    let inputs = bench::collect_inputs(&a.inputs)?;
    if inputs.is_empty() {
        bail!("no PNG/JPEG/TGA images found");
    }
    let mut lambdas = a.lambdas.clone();
    if !lambdas.contains(&0.0) {
        lambdas.insert(0, 0.0);
    }
    let cfg = BenchConfig {
        inputs,
        formats: a.formats.clone(),
        lambdas,
        effort: a.effort,
        entropy: a.entropy,
        rdo: RdoParams {
            verify_zstd_level: Some(a.zstd_level),
            ..a.rdo.params(0.0)
        },
        zstd_level: a.zstd_level,
        deflate_level: a.deflate_level,
    };
    println!(
        "Benchmarking {} image(s) × {} format(s) × {} lambda(s), effort {}, zstd -{}, deflate -{}",
        cfg.inputs.len(),
        cfg.formats.len(),
        cfg.lambdas.len(),
        cfg.effort,
        cfg.zstd_level,
        cfg.deflate_level
    );
    let rows = bench::run(&cfg, |r| println!("{}", bench::row_line(r)))?;
    let md = bench::summary_markdown(&rows);
    println!("\n{md}");
    if let Some(p) = &a.csv {
        bench::write_csv(&rows, p)?;
        println!("wrote {}", p.display());
    }
    if let Some(p) = &a.markdown {
        std::fs::write(p, &md)?;
        println!("wrote {}", p.display());
    }
    Ok(())
}

fn run_check(a: CheckArgs) -> Result<()> {
    use mipple::check;
    let images = check::corpus(a.corpus.as_deref(), a.limit, a.size)?;
    let baseline = a
        .baseline
        .clone()
        .unwrap_or_else(|| check::default_baseline_path(a.corpus.as_deref()));
    let mut lambdas = a.lambdas.clone();
    if !lambdas.contains(&0.0) {
        lambdas.insert(0, 0.0);
    }
    let zstd_level = 19;
    let cfg = BenchConfig {
        inputs: Vec::new(),
        formats: a.formats.clone(),
        lambdas,
        effort: a.effort,
        entropy: a.entropy,
        rdo: RdoParams {
            verify_zstd_level: Some(zstd_level),
            ..a.rdo.params(0.0)
        },
        zstd_level,
        deflate_level: 9,
    };
    let corpus_desc = match &a.corpus {
        Some(d) => format!(
            "{} (first {})",
            d.file_name().and_then(|n| n.to_str()).unwrap_or("corpus"),
            a.limit
        ),
        None => format!("synthetic {}x{}", a.size, a.size),
    };
    println!(
        "Checking {} image(s) [{corpus_desc}] × {} format(s) × λ {:?}, effort {}{}",
        images.len(),
        cfg.formats.len(),
        cfg.lambdas,
        cfg.effort,
        match cfg.entropy {
            EntropyMode::Off => ", entropy off",
            EntropyMode::On => ", entropy on",
            EntropyMode::Auto => ", entropy auto",
        }
    );
    let t = Instant::now();
    let entries = check::run(&images, &cfg, |_| {})?;
    println!("encoded in {:.1} s\n", t.elapsed().as_secs_f64());
    if a.update_baseline {
        let meta = vec![
            format!("mipple check baseline, mipple {}", env!("CARGO_PKG_VERSION")),
            format!(
                "corpus: {corpus_desc}; effort {}; entropy {:?}; zstd -{zstd_level}, deflate -9",
                a.effort, a.entropy
            ),
            "regenerate with: mipple check --update-baseline (same corpus flags)".to_string(),
        ];
        check::write_baseline(&baseline, &meta, &entries)?;
        println!("wrote baseline {} ({} entries)", baseline.display(), entries.len());
        return Ok(());
    }
    let (meta, base) = check::read_baseline(&baseline)?;
    println!(
        "baseline {}: {}\n",
        baseline.display(),
        meta.get(1).map_or("", String::as_str)
    );
    let th = check::Thresholds {
        max_bd_rate: a.max_bd_rate,
        max_psnr_drop: a.max_psnr_drop,
        max_size_growth: a.max_size_growth,
        max_image_psnr_drop: a.max_image_psnr_drop,
        max_slowdown: a.max_slowdown,
    };
    let rep = check::compare(&base, &entries, &th)?;
    print!("{}", rep.text);
    for w in &rep.warnings {
        println!("warning: {w}");
    }
    if rep.passed() {
        println!("\nPASS: no regressions vs baseline");
        Ok(())
    } else {
        println!("\nFAIL: {} regression(s)", rep.failures.len());
        for f in &rep.failures {
            println!("  - {f}");
        }
        std::process::exit(1);
    }
}
