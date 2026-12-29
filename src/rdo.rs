//! Rate-distortion optimization of already-encoded GPU blocks.
//!
//! The GPU format is fixed-rate, so "rate" here means bits *after* a downstream LZ compressor
//! (any LZ77 family; we measure with Zstd and Deflate). For each block, in storage order, we try alternative
//! encodings that copy bytes from recently emitted blocks — whole blocks, endpoint fields or
//! index fields, with the other field re-optimized — and keep the one minimizing
//!
//! ```text
//! J = smooth_scale(block) * SSE / 16  +  lambda * estimated_LZ_bits
//! ```
//!
//! The rate estimate is a greedy LZ parse against a sliding window ([`LzModel`]). Smooth
//! blocks get a distortion multiplier because gradients band visibly under RDO, and a hard
//! cap on error growth keeps any single block from getting much worse than its base encoding.

use crate::bc1;
use crate::bc4;
use crate::bc7;
use crate::eac;
use crate::etc;
use crate::format::Format;
use crate::ranker::bc4::{Rank1, RankSrc1};
use crate::ranker::bc5::{RankBlock, RankSrc};
use crate::ranker::bc7::{RankBlock7, RankSrc7};
use crate::surface::{Block, Rgba, block_sse};

/// λ of ASTC's default light RDO pass by footprint texel count ([`RdoParams::default_for`]);
/// footprints between interpolate linearly ([`RdoParams::astc_default_lambda`]).
/// At effort 5 on Kodak-24, 4x4 / 6x6 / 8x8 cost 0.005 / 0.021 / 0.007 dB PSNR for Zstd-19 files
/// 0.7% / 2.8% / 2.3% smaller than no RDO (λ 0.06 / 0.5 / 1: 0.028 / 0.062 / 0.032 dB for 1.6% /
/// 5.4% / 5.9%). Block SSE grows with the footprint, so a given λ weighs rate less in large blocks:
/// past 8x8 the knots (10x8, 10x10, 12x10, 12x12) are where an effort-0 λ step costs about 0.007 dB
/// per 1% of Zstd size, as the smaller footprints' do (λ 0.5 there cost 0.003-0.009 dB for 2.5-4.4%).
const ASTC_DEFAULT_LAMBDA: [(f32, f32); 7] = [
    (16.0, 0.03),
    (36.0, 0.3),
    (64.0, 0.5),
    (80.0, 2.0),
    (100.0, 3.5),
    (120.0, 4.5),
    (144.0, 6.0),
];

/// Effort 0's floor on [`ASTC_DEFAULT_LAMBDA`], by texel count (0 elsewhere below 36: 4x4-5x5 and
/// 6x6 keep the base λ). Effort 0's plain encode is coarser, so the light pass can trade more rate
/// before PSNR drops below astcenc's fast preset. On Kodak-24 (cloud, one thread) these λ beat fast
/// on PSNR, SSIM, Zstd-19 and Deflate-9 size and time at 8x5-10x8; the base λ there left files
/// larger than fast's. At 6x5 the base λ (0.219) left Zstd files 0.08% larger than fast's at
/// +0.14 dB; 0.26 makes them 0.41% smaller than that for 0.008 dB (Kodak-24, local).
/// Effort 1 and up keep the base table, which already beats astcenc's thorough preset.
const ASTC_E0_LAMBDA: [(f32, f32); 8] = [
    (25.0, 0.0),
    (30.0, 0.26),
    (36.0, 0.0),
    (40.0, 0.85),
    (48.0, 1.5),
    (50.0, 2.0),
    (60.0, 3.0),
    (80.0, 3.0),
];

/// The largest ASTC footprint, in texels, whose light pass runs [`RdoParams::light`]'s quick form.
/// On Kodak-24 at effort 0 (local, one thread) the quick form's files are 0.08-0.29% smaller than
/// the full pass's at 4x4-8x5, for 0.004-0.006 dB, in 0.2-0.4 s less; at 8x8, 10x10 and 12x12 they
/// are 0.15-0.33% larger, and it saves only 0.05-0.2 s.
const LIGHT_MAX_TEXELS: u32 = 40;

/// Piecewise linear through `knots` (sorted by x), flat beyond the ends.
fn knot_interp(knots: &[(f32, f32)], x: f32) -> f32 {
    if x <= knots[0].0 {
        return knots[0].1;
    }
    knots
        .windows(2)
        .find(|w| x <= w[1].0)
        .map_or(knots[knots.len() - 1].1, |w| {
            w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / (w[1].0 - w[0].0)
        })
}

/// How RDO trades quality for size: `RdoParams::default()` or [`RdoParams::default_for`], with what should be
/// different set on it. [`RdoParams::lambda`] is the setting that matters.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RdoParams {
    /// Rate weight. 0 disables RDO. Typical range 0.25 – 8.
    pub lambda: f32,
    /// LZ lookback window in bytes for the rate model. `None` picks a per-format default
    /// ([`RdoParams::window_for`]).
    #[doc(hidden)]
    pub window: Option<usize>,
    /// How many previous blocks to try copying from (capped by the window). `None` picks a
    /// per-format default ([`RdoParams::max_back_for`]).
    #[doc(hidden)]
    pub max_back: Option<usize>,
    /// Partial-span candidates are only tried for the nearest this many previous blocks; farther
    /// ones get only whole-block and whole-field copies. `None` picks a per-format default
    /// ([`RdoParams::span_back_for`]).
    #[doc(hidden)]
    pub span_back: Option<usize>,
    /// After the search, try replacing one field (endpoints or indices, per BC4 half for BC5)
    /// of the chosen block with that field of each of this many previous blocks. `None` picks a
    /// per-format default ([`RdoParams::refine_back_for`]); 0 disables it. For ASTC, how far back
    /// the reweight and refit candidates look instead (default 256).
    #[doc(hidden)]
    pub refine_back: Option<usize>,
    /// Beyond `max_back`, try the endpoints of earlier blocks up to this far back (BC1/BC7: capped
    /// by the window), re-indexed: each distinct pair once, at its nearest position, and only when
    /// its error leaves it a chance (BC1: a cheap lower bound; BC4/BC5: the exact error, and only
    /// the lowest few). `None` picks a per-format default ([`RdoParams::far_back_for`]); 0
    /// disables it. BC1/BC4/BC5/BC7 only.
    #[doc(hidden)]
    pub far_back: Option<usize>,
    /// Channel standard deviation at which a block gets half of `smooth_scale`'s extra weight
    /// (see [`smooth_factor`]).
    #[doc(hidden)]
    pub smooth_std: f32,
    /// How much more an error counts in a perfectly flat block, which protects gradients. It falls towards 1 as blocks
    /// get busier.
    pub smooth_scale: f32,
    /// When positive (and `row` is known), smoothness is measured over the four 8x8 windows
    /// (2x2 blocks) that contain the block, the windows SSIM is computed over, with this standard
    /// deviation at half weight, instead of over the block alone with `smooth_std` (see
    /// [`smooth_map`]). 0 uses the block alone.
    #[doc(hidden)]
    pub smooth_window_std: f32,
    /// Weight γ of an extra luma error term (`None` picks the per-format default, see
    /// [`RdoParams::luma_weight_for`]; 0 disables it): a candidate's distortion gains γ·3 times
    /// the squared error of its Rec. 709 luma (smooth-weighted like the RGB error), so of two
    /// candidates with equal RGB error the one whose error lies along luma, which SSIM measures,
    /// costs more. Added only when a candidate could become the block's best or runner-up, so
    /// every lower bound on J stays valid.
    #[doc(hidden)]
    pub luma_weight: Option<f32>,
    /// Reject candidates whose RMS error exceeds this multiple of the base encoding's.
    pub max_rms_ratio: f32,
    /// ... unless it is within this RMS per channel: blocks the base encodes almost exactly would
    /// otherwise have almost no room to move.
    pub min_rms: f32,
    /// Bytes of blocks per independently optimized chunk (enables parallelism; matches are not
    /// searched across chunk boundaries). Sized in bytes so the window-sized stretch at the start
    /// of each chunk that cannot see the previous chunk is the same fraction for 8- and 16-byte
    /// formats. Kept independent of the thread count so output does not depend on the machine.
    /// `None` picks a per-format default ([`RdoParams::chunk_bytes_for`]).
    #[doc(hidden)]
    pub chunk_bytes: Option<usize>,
    /// Hash-chain depth for the match finder.
    #[doc(hidden)]
    pub chain_depth: usize,
    /// After optimizing a chunk, compress it with real Zstd at this level and revert the
    /// chunk to its base encoding if RDO did not make it smaller. `None` skips the check, and
    /// BC7 skips it for chunks the rate model says shrank to [`VERIFY_SKIP7`] or less, and the
    /// other formats for chunks Zstd level 1 shrinks to [`VERIFY_QUICK`] or less. ASTC checks only
    /// chunks level 1 says grew, at no more than level 15 (see `astc::encode::rdo`).
    #[doc(hidden)]
    pub verify_zstd_level: Option<i32>,
    /// BC7: refit endpoints with the entropy-reduced quantization (set when the base encode
    /// used [`crate::format::BlockOpts::reduce_entropy`]).
    #[doc(hidden)]
    pub reduce_entropy: bool,
    /// Localized search (BC4, BC5, BC7): beyond `max_back`, the format's learned ranker
    /// ([`crate::ranker`]) picks this many earlier blocks of the chunk for the full search. `None` picks a per-format default ([`RdoParams::local_k_for`]); 0 disables it.
    #[doc(hidden)]
    pub local_k: Option<usize>,
    /// BC7 localized search: how many blocks back the ranker's prefilter scans. `None` picks
    /// 512 (`LOCAL7_REACH`).
    #[doc(hidden)]
    pub local_reach: Option<usize>,
    /// BC7 localized search: blocks each prefilter key passes to the ranker. `None` picks 8
    /// (`LOCAL7_M`).
    #[doc(hidden)]
    pub local_m: Option<usize>,
    /// Blocks per row of the surface (blocks are in raster order), or 0 when unknown. The
    /// localized search also tries the blocks around the one directly above.
    #[doc(hidden)]
    pub row: usize,
    /// Deferred decision: when a block's runner-up scores within this fraction of its best, the
    /// next block is searched after each and the pair with the lower total kept. `None` picks a
    /// per-format default ([`RdoParams::defer_for`]); 0 disables it.
    #[doc(hidden)]
    pub defer: Option<f32>,
    /// The source is a tangent-space normal map stored as X and Y with Z reconstructed (BC5,
    /// EAC RG11): each block's distortion is scaled by how far its XY errors move the unit
    /// normal, which is the error lit shading sees ([`normal_factor`]).
    #[doc(hidden)]
    pub normal_map: bool,
    /// For normal maps stored as X and Y, how strongly each block's error counts by how far it moves the unit normal: 1
    /// is the first-order error of the reconstructed normal, 0 plain XY error. The default 4 over-weights tilted blocks, which
    /// lit PSNR on Poly Haven normal maps favors (BD-rate -1.2% vs 0, -0.3% vs 1).
    pub normal_weight: f32,
    /// ASTC: run the light pass's quick form, set by [`RdoParams::light_astc`] when it leaves
    /// `max_back` and `refine_back` at 1, at 4x4-8x5 (up to 40 texels). Each block tries only the
    /// previous block: copied whole, its endpoints with this block's weights, and its weights with
    /// endpoints refitted to this block (see [`RdoParams::light_refit`]). Rates come from a proxy
    /// rather than the LZ model's parse (see `astc::encode::rdo`).
    #[doc(hidden)]
    pub light: bool,
    /// Whether the light pass tries the previous block's weights with endpoints refitted to this
    /// block; [`RdoParams::light_astc`] leaves it off at effort 0 below 36 texels (4x4-6x5), where
    /// it was 4.5% of the encode time for 0.01-0.05% of the size (Kodak 24). At 6x6 and 8x5 it
    /// gains 0.08% and 1.2% (effort 0's λ is higher there), so it stays.
    #[doc(hidden)]
    pub light_refit: bool,
}

impl Default for RdoParams {
    fn default() -> Self {
        Self {
            lambda: 0.0,
            window: None,
            // Wide search for whole-block and whole-field copies, partial spans only nearby:
            // far spans rarely win (BC1/BC5 within ~1% of trying them everywhere).
            max_back: None,
            span_back: None,
            refine_back: None,
            far_back: None,
            // 4x falling as k²/(k²+std²) with k = 12 (was 5x ramping linearly to 1 at std 14): the
            // linear ramp left busy-but-gradual blocks unprotected and over-weighted the flattest.
            // Kodak-24 BC7 vs Oodle Texture at λ 10-40 went from +1.8..+3.1% to -0.6..-1.5% size at
            // equal RMSE while staying ahead at equal SSIM; BC1/BC4 gained at equal RMSE too.
            smooth_std: 12.0,
            smooth_scale: 4.0,
            // Neighbourhood rather than block smoothness: Kodak-24 BC7 BD-PSNR −0.68%, BD-SSIM
            // −0.42% at λ 0.5-4, and smaller at equal RMSE and SSIM than Oodle Texture in every
            // cell at λ 10-40 (a 12x12 window, k 12-24 and per-channel averaging all did worse).
            smooth_window_std: 16.0,
            luma_weight: None,
            max_rms_ratio: 10.0,
            // 3 rather than 1.5: −5% BD-rate for BC4/BC5 on Kodak (smooth single-channel blocks
            // were stuck at their base encoding), BC1/BC7 within ±0.1%.
            min_rms: 3.0,
            chunk_bytes: None,
            chain_depth: 16,
            verify_zstd_level: Some(19),
            reduce_entropy: false,
            local_k: None,
            local_reach: None,
            local_m: None,
            row: 0,
            defer: None,
            normal_map: false,
            normal_weight: 4.0,
            light: false,
            light_refit: true,
        }
    }
}

/// ETC1S's default λ: its codebooks are what makes it small, and at λ 0 they hold as many codes
/// as fit. On the Kodak images 5 gives 34.2 dB at 1.31 bits per pixel; basisu's own default, 32.3 dB at 1.14.
pub const ETC1S_DEFAULT_LAMBDA: f32 = 5.0;

impl RdoParams {
    pub fn with_lambda(lambda: f32) -> Self {
        Self {
            lambda,
            ..Self::default()
        }
    }

    /// The λ of ASTC's default light RDO pass at `effort` ([`RdoParams::default_for`]); 0 for
    /// other formats.
    pub fn astc_default_lambda(format: Format, effort: u8) -> f32 {
        match format {
            crate::format::astc!() => {
                // Piecewise linear in the texel count between the tuned footprints.
                let (bw, bh) = format.block_dims();
                let n = (bw * bh) as f32;
                let base = knot_interp(&ASTC_DEFAULT_LAMBDA, n);
                if effort == 0 {
                    base.max(knot_interp(&ASTC_E0_LAMBDA, n))
                } else {
                    base
                }
            }
            _ => 0.0,
        }
    }

    /// Default settings for `format` at the default effort: RDO off, except for ASTC, which gets
    /// a light pass that looks one block back at [`RdoParams::astc_default_lambda`], and ETC1S, whose size λ sets
    /// ([`ETC1S_DEFAULT_LAMBDA`]).
    pub fn default_for(format: Format) -> Self {
        Self::default().light_astc(format, crate::format::DEFAULT_EFFORT)
    }

    /// For ASTC formats, the light pass (which only looks one block back, and is much faster) with its default λ at
    /// `effort`; set [`RdoParams::lambda`] after it for another. For ETC1S its default λ. Other formats are returned
    /// unchanged.
    pub fn light_astc(self, format: Format, effort: u8) -> Self {
        if format == Format::Etc1s {
            return Self {
                lambda: ETC1S_DEFAULT_LAMBDA,
                ..self
            };
        }
        if !format.is_astc() {
            return self;
        }
        let (max_back, refine_back) = (self.max_back.or(Some(1)), self.refine_back.or(Some(1)));
        let (bw, bh) = format.block_dims();
        Self {
            lambda: Self::astc_default_lambda(format, effort),
            max_back,
            refine_back,
            light: max_back == Some(1) && refine_back == Some(1) && bw * bh <= LIGHT_MAX_TEXELS,
            light_refit: effort > 0 || bw * bh >= 36,
            ..self
        }
    }

    pub fn enabled(&self) -> bool {
        self.lambda > 0.0
    }

    /// Largest block SSE a candidate may have, given the base encoding's.
    fn error_limit(&self, base_err: u64, channels: f64) -> u64 {
        let ratio2 = (self.max_rms_ratio as f64).powi(2);
        let floor = 16.0 * channels * (self.min_rms as f64).powi(2);
        (base_err as f64 * ratio2 + floor) as u64
    }

    /// The rate model's window: by default 16 KiB for BC7, 8 KiB for BC1, 3 KiB for BC5, 2 KiB
    /// for BC4. BC7 gains most from distant history (Oodle-matched sizes 2-5% smaller than with
    /// 2 KiB windows and 16 KiB chunks) and has the time to spare; BC7 and BC1 need it for the
    /// far searches ([`RdoParams::far_back_for`]). A wider window alone changes little; it is the
    /// search depth it allows (`max_back`, capped at window / block size) that counts. BC5 at
    /// 3 KiB could search 192 blocks deep (Kodak-24 BD-rate −2.8% vs 2 KiB for 1.36× the time);
    /// it searches 128 deep plus the localized search's picks instead.
    #[doc(hidden)]
    pub fn window_for(&self, format: Format) -> usize {
        self.window.unwrap_or(match format {
            Format::Bc6h | Format::Bc6hSf16 | Format::Bc7 | Format::Uastc | Format::Etc1s | crate::format::astc!() => {
                16 * 1024
            }
            Format::Bc1 | Format::Bc3 | Format::Etc2Rgb | Format::Etc2Rgba | Format::Etc2RgbA1 => 8 * 1024,
            Format::Bc5 | Format::EacRg11 | Format::EacRg11Snorm => 3072,
            Format::Bc4 | Format::EacR11 | Format::EacR11Snorm => 2048,
        })
    }

    /// Exhaustive search depth: by default 128 for BC5 and BC4 with the localized search (the
    /// ranker's picks beyond it are worth more than blocks 129-192: BC5 Kodak-8 BD-rate −0.9% vs
    /// 192 deep without it, held-out Poly Haven 1k textures −0.4%, same time; BC4 held-out Poly
    /// Haven −0.71% vs 256 deep without it, same time), 32 for BC7 with it (as good as 64 on
    /// held-out Poly Haven textures), 256 otherwise.
    #[doc(hidden)]
    pub fn max_back_for(&self, format: Format) -> usize {
        // BC7 8 rather than 32 (the localized search finds the rest): 16 was Kodak-24 BD-rate
        // -0.00%; 8 is about 5% faster for 0.1 point of the λ 40 equal-RMSE lead over Oodle.
        self.max_back.unwrap_or(match self.local_k_for(format) {
            0 => 256,
            _ if format == Format::Bc7 => 8,
            _ => 128,
        })
    }

    /// Partial-span distance: 8 for BC1/BC4, off for BC5 and BC7, where spans almost never win
    /// (Kodak-24 BD-rate +0.00% and +0.02% without them, for 11% and 7% less time), and off for
    /// ETC2/EAC, which have no span candidates.
    #[doc(hidden)]
    pub fn span_back_for(&self, format: Format) -> usize {
        self.span_back.unwrap_or(match format {
            Format::Bc1 | Format::Bc4 => 8,
            _ => 0,
        })
    }

    /// Localized-search picks: by default 16 for BC5, 8 for BC7, 32 for BC4 (each with its own
    /// ranker), off for BC1.
    #[doc(hidden)]
    pub fn local_k_for(&self, format: Format) -> usize {
        // BC7 8 rather than 16: Kodak-24 BD-rate -0.01%, 8% less time.
        self.local_k.unwrap_or(match format {
            Format::Bc7 => 8,
            Format::Bc5 => 16,
            Format::Bc4 => 32,
            _ => 0,
        })
    }

    /// Far-endpoint search depth: by default the whole 8 KiB window for BC1 (1024 blocks; Kodak-24
    /// BD-rate −0.55% for 1.09× the time, −0.59% at 2048 blocks for 1.16×) and the whole 16 KiB
    /// window for BC7 (1024 blocks: past `max_back`, whole-block copies and endpoint re-indexes
    /// only; Kodak-8 BD-rate −1.46% for 1.25× the time, −0.85% at 512 blocks for 1.07×, −1.67% at
    /// 2048), and 1024 blocks for BC4/BC5, past their windows (exact errors, only the
    /// [`FAR_TOP_K`] lowest LZ-costed, gated by [`FAR4_GATE`]; Kodak-24 BD-rate BC4 −0.20%, BC5
    /// −0.56% for 1.13× / 1.08× the time).
    #[doc(hidden)]
    pub fn far_back_for(&self, format: Format) -> usize {
        self.far_back.unwrap_or(match format {
            Format::Bc1 | Format::Bc4 | Format::Bc5 | Format::Bc7 => 1024,
            _ => 0,
        })
    }

    /// Field-swap refinement depth: by default 256 for BC1/BC4/BC7 (Kodak-24 BD-rate −1.0% /
    /// −0.4% / −0.1%; for BC7 it also trims 0.3-0.9 points off the equal-RMSE gap to Oodle at
    /// λ 10-40, for 1.07× the time), off for BC5 (−0.2% at depth 32, −0.3% at 256, but BC5 RDO
    /// has no time to spare against bc7enc_rdo). For EAC 256 (RG11 Kodak-8: 2-4% smaller at
    /// λ 0.5-2 for 0.04-0.16 dB), off for ETC2 RGB (Kodak-8: even, so not worth its time).
    /// BC7 refines 64 deep: 128 is 1.08-1.10× slower (cloud A/B, Kodak-24, λ 1 / 10) for 0.1-0.2
    /// points of the λ 20-40 leads over Oodle, 256 another 11-13% for 0.1-0.2 more.
    #[doc(hidden)]
    pub fn refine_back_for(&self, format: Format) -> usize {
        self.refine_back.unwrap_or(match format {
            Format::Bc7 => 64,
            Format::Bc1 | Format::Bc3 | Format::Bc4 => 256,
            Format::Etc2Rgba | Format::EacR11 | Format::EacRg11 => 256,
            Format::EacR11Snorm | Format::EacRg11Snorm => 256,
            Format::Bc5 | Format::Bc6h | Format::Bc6hSf16 | Format::Etc2Rgb | Format::Etc2RgbA1 => 0,
            Format::Uastc => crate::uastc::rdo::REFINE_BACK,
            Format::Etc1s | crate::format::astc!() => 0,
        })
    }

    /// Luma error weight (see [`RdoParams::luma_weight`]): by default [`BC7_LUMA_WEIGHT`] for
    /// BC7, 0 for other formats; always 0 for normal maps and formats that do not weigh all of R,
    /// G and B.
    #[doc(hidden)]
    pub fn luma_weight_for(&self, format: Format) -> f32 {
        let w = format.error_weights();
        if self.normal_map || w[..3].contains(&0) {
            return 0.0;
        }
        self.luma_weight
            .unwrap_or(if format == Format::Bc7 { BC7_LUMA_WEIGHT } else { 0.0 })
    }

    /// Deferred-decision margin: by default 0.3 (a runner-up within 30% of the best), 0.15 for
    /// BC7 (0.3 is about 5% slower for 0.1 point of the λ 20-40 equal-RMSE lead over Oodle).
    #[doc(hidden)]
    pub fn defer_for(&self, format: Format) -> f32 {
        self.defer.unwrap_or(if format == Format::Bc7 { 0.15 } else { 0.3 })
    }

    /// Bytes per independently optimized chunk: by default 64 KiB for BC7 (6 chunks per Kodak
    /// image; 128 KiB is about −0.9% BD-rate for the same CPU time, and the same wall time when many
    /// images share one pool, but one image alone is 1.6× the wall time at 22 threads, since its few
    /// long chunks are the critical path), 16 KiB for the others (1024 BC5
    /// or 2048 BC1/BC4 blocks, 24 or 12 chunks per Kodak image, about +0.03% BD-rate vs 64 KiB
    /// chunks at a 2 KiB window).
    #[doc(hidden)]
    pub fn chunk_bytes_for(&self, format: Format) -> usize {
        self.chunk_bytes
            .unwrap_or(if matches!(format, Format::Bc7 | Format::Uastc) {
                64 * 1024
            } else {
                16 * 1024
            })
    }
}

/// What the RDO pass did.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct RdoStats {
    pub blocks: usize,
    pub changed: usize,
    /// Chunks reverted to their base encoding because real Zstd did not shrink them.
    pub reverted_chunks: usize,
    /// Rate-model estimate for the base encoding, in bits.
    pub est_bits_before: f64,
    /// Rate-model estimate after RDO, in bits.
    pub est_bits_after: f64,
}

impl RdoStats {
    /// Sums two sets of statistics.
    #[doc(hidden)]
    pub fn merge(a: RdoStats, b: RdoStats) -> RdoStats {
        RdoStats {
            blocks: a.blocks + b.blocks,
            changed: a.changed + b.changed,
            reverted_chunks: a.reverted_chunks + b.reverted_chunks,
            est_bits_before: a.est_bits_before + b.est_bits_before,
            est_bits_after: a.est_bits_after + b.est_bits_after,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// LZ rate model
// ---------------------------------------------------------------------------------------------

/// Default BC7 [`RdoParams::luma_weight`]. Kodak-24 (Zstd-19, λ 0-16) against 0: the BD-rate gap to
/// Basis XUBC7 (bc7e level 2) at equal luma SSIM falls from +16.2% to +12.9%, at equal PSNR it moves
/// from −8.5% to −8.3%; against Oodle Texture 2.9.16 at λ 10-40 every cell stays ahead (equal RMSE
/// λ 20 −1.0% → −0.7%, the thinnest; equal SSIM gains 0.4-0.9 points). 0.3 / 0.5 close the SSIM gap
/// to +12.4% / +10.4% for a λ 20 RMSE lead of −0.6% / −0.1%; weighting only the mean-removed luma
/// error, or by flatness instead of the smooth weight, did no better for the same lead. At the same
/// λ it encodes at higher quality (λ 1: 41.64 → 42.06 dB) and takes longer; at equal PSNR and size
/// it costs 1.04× / 1.05× the time at λ 1 / 4 (λ 1.19 / 4 against λ 1 / 3.36 without it).
pub const BC7_LUMA_WEIGHT: f32 = 0.25;

const HASH_BITS: u32 = 13;

thread_local! {
    /// [`LzModel::give_back`]'s model.
    static MODEL_CACHE: std::cell::RefCell<Option<LzModel>> = const { std::cell::RefCell::new(None) };
}

/// The most hash-chain entries a match search looks at ([`LzModel::new`]'s `depth`).
const RING: usize = 16;

/// A hash bucket's newest positions, newest first (−1: none): the first [`RING`] entries of its
/// hash chain in one cache line, so a search reads them without chasing links.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Bucket([i32; RING]);

/// Mask of bytes `lo..hi` of a 16-byte block read as a little-endian `u128`.
#[inline(always)]
fn byte_mask(lo: usize, hi: usize) -> u128 {
    let upto = |k: usize| if k >= 16 { u128::MAX } else { (1u128 << (8 * k)) - 1 };
    upto(hi) & !upto(lo)
}

/// `a[lo..hi] == b[lo..hi]` as one 128-bit compare (a slice compare of runtime length calls `bcmp`,
/// about 3% of BC7 RDO time).
#[inline(always)]
fn same_bytes(a: &[u8; 16], b: &[u8; 16], lo: usize, hi: usize) -> bool {
    (u128::from_le_bytes(*a) ^ u128::from_le_bytes(*b)) & byte_mask(lo, hi) == 0
}

#[inline]
fn hash3(a: u8, b: u8, c: u8) -> usize {
    let v = a as u32 | (b as u32) << 8 | (c as u32) << 16;
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

/// Parser state carried from one block to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LzState {
    /// Recent match offsets, most recent first (Zstd keeps three "repeat offsets" that are
    /// coded far more cheaply than a new offset).
    pub reps: [usize; 3],
    /// The previous block ended inside a match, so a repeat match at the start of the next
    /// block simply extends it (one long match in the real compressor).
    pub tail_match: bool,
}

/// [`LzModel::snapshot`]: the model's length, parser state and literal statistics.
#[derive(Clone, Copy, Debug)]
pub struct LzUndo {
    len: usize,
    state: LzState,
    max_count: u32,
    total: u32,
}

/// The cost in bits of a literal byte seen `count` times in `total` bytes (order-0, add-one
/// smoothed, at most 10 bits), as [`LzModel`] prices literals.
pub(crate) fn literal_bits(count: u32, total: u32) -> f32 {
    let p = (count as f32 + 1.0) / (total as f32 + 256.0);
    (-p.log2()).min(10.0)
}

/// [`literal_bits`] for every byte value, with the statistics of `sample` (as
/// [`LzModel::set_literals`] fixes them).
pub(crate) fn literal_costs(sample: &[u8]) -> [f32; 256] {
    let mut counts = [0u32; 256];
    for &b in sample {
        counts[b as usize] += 1;
    }
    std::array::from_fn(|b| literal_bits(counts[b], sample.len() as u32))
}

/// The cost in bits of a match's length, `1 + 2·log2(len − 1)`, as [`LzModel`] prices it (the
/// offset is extra).
pub(crate) fn match_len_bits(len: usize) -> f32 {
    1.0 + 2.0 * (len.max(1) as f32 - 1.0).log2()
}

/// A crude model of an LZ77 + entropy coder: greedy parse, order-0 literal costs,
/// offset cost ~ log2(distance), cheaper repeat-offset matches, and near-free extension of a
/// match that runs across block boundaries.
pub struct LzModel {
    hist: Vec<u8>,
    head: Vec<Bucket>,
    /// The position each one pushed out of its bucket, for [`undo`](Self::undo).
    prev: Vec<i32>,
    counts: [u32; 256],
    max_count: u32,
    total: u32,
    /// `lit_cost` per byte value for the current statistics (refreshed on push).
    lit: Box<[f32; 256]>,
    /// `log2(offset)` for every offset up to the window.
    off_log2: Vec<f32>,
    /// Match length cost, `1 + 2·log2(len − 1)`, for lengths up to a 16-byte block.
    len: [f32; 17],
    /// `rem[r]`: a lower bound on the bits for any `r` bytes that don't continue the previous
    /// block's match (see [`min_cost`](Self::min_cost)), with slack for float summation order.
    rem: [f32; 17],
    state: LzState,
    window: usize,
    depth: usize,
    /// Literal statistics were fixed by [`set_literals`](Self::set_literals): `push` leaves them.
    frozen: bool,
    /// One extra match offset checked at every position, beyond the window if need be (0: none).
    pub hint: usize,
}

impl LzModel {
    pub fn new(window: usize, depth: usize) -> Self {
        assert!(depth <= RING, "chain depth {depth} over {RING}");
        let mut m = Self {
            hist: Vec::new(),
            head: vec![Bucket([-1; RING]); 1 << HASH_BITS],
            prev: Vec::new(),
            counts: [0; 256],
            max_count: 0,
            total: 0,
            lit: Box::new([(256f32).log2(); 256]),
            off_log2: (0..=window.max(16)).map(|o| (o as f32).log2()).collect(),
            len: std::array::from_fn(match_len_bits),
            rem: [0.0; 17],
            state: LzState::default(),
            window,
            depth,
            frozen: false,
            hint: 0,
        };
        m.refresh_rem();
        m
    }

    /// [`new`](Self::new), reusing this thread's last model given back with
    /// [`give_back`](Self::give_back) if there is one: its half-megabyte of hash buckets and its
    /// history are refilled instead of allocated (fresh pages per 16 KiB chunk add up).
    pub fn take_cached(window: usize, depth: usize) -> Self {
        let Some(mut m) = MODEL_CACHE.with_borrow_mut(Option::take) else {
            return Self::new(window, depth);
        };
        assert!(depth <= RING, "chain depth {depth} over {RING}");
        m.hist.clear();
        m.head.fill(Bucket([-1; RING]));
        m.prev.clear();
        m.counts = [0; 256];
        m.max_count = 0;
        m.total = 0;
        m.lit.fill((256f32).log2());
        if m.off_log2.len() != window.max(16) + 1 {
            m.off_log2 = (0..=window.max(16)).map(|o| (o as f32).log2()).collect();
        }
        m.state = LzState::default();
        m.window = window;
        m.depth = depth;
        m.frozen = false;
        m.hint = 0;
        m.refresh_rem();
        m
    }

    /// Keeps this model for the thread's next [`take_cached`](Self::take_cached).
    pub fn give_back(self) {
        MODEL_CACHE.with_borrow_mut(|c| *c = Some(self));
    }

    /// Fixes the literal statistics to those of `sample` (order-0, add-one smoothed) instead of
    /// learning them from the pushed bytes.
    pub fn set_literals(&mut self, sample: &[u8]) {
        self.counts = [0; 256];
        for &b in sample {
            self.counts[b as usize] += 1;
        }
        self.total = sample.len() as u32;
        self.max_count = self.counts.iter().copied().max().unwrap_or(0);
        self.refresh_literals();
        self.frozen = true;
    }

    fn refresh_literals(&mut self) {
        for b in 0..256 {
            self.lit[b] = literal_bits(self.counts[b], self.total);
        }
        self.refresh_rem();
    }

    /// Recomputes [`rem`](Self::rem) for the current literal statistics: the cheapest cover of
    /// `r` bytes by the cheapest literal and repeat-offset matches (every other token costs more).
    fn refresh_rem(&mut self) {
        let p = (self.max_count as f32 + 1.0) / (self.total as f32 + 256.0);
        let lit = (-p.log2()).min(10.0);
        let mut lb = [0f32; 17];
        for r in 1..=16 {
            let mut b = lit + lb[r - 1];
            for l in 3..=r {
                b = b.min(3.0 + self.len_cost(l) + lb[r - l]);
            }
            lb[r] = b;
        }
        self.rem = std::array::from_fn(|r| if r == 0 { 0.0 } else { lb[r] * 0.999 - 0.01 });
    }

    /// Appends emitted bytes to the history and updates the match finder and statistics.
    pub fn push(&mut self, bytes: &[u8], state: LzState) {
        for &b in bytes {
            self.hist.push(b);
            self.prev.push(-1);
            if !self.frozen {
                self.counts[b as usize] += 1;
                self.max_count = self.max_count.max(self.counts[b as usize]);
                self.total += 1;
            }
            let n = self.hist.len();
            if n >= 3 {
                let q = n - 3;
                let h = hash3(self.hist[q], self.hist[q + 1], self.hist[q + 2]);
                let b = &mut self.head[h].0;
                self.prev[q] = b[RING - 1];
                b.copy_within(0..RING - 1, 1);
                b[0] = q as i32;
            }
        }
        self.state = state;
        if !self.frozen {
            self.refresh_literals();
        }
    }

    /// What [`undo`](Self::undo) needs to take back the blocks pushed after this call.
    pub fn snapshot(&self) -> LzUndo {
        LzUndo {
            len: self.hist.len(),
            state: self.state,
            max_count: self.max_count,
            total: self.total,
        }
    }

    /// Takes back every push since `u` was taken (the hash chains, statistics and parser
    /// state are restored exactly).
    pub fn undo(&mut self, u: &LzUndo) {
        let (l, n) = (u.len, self.hist.len());
        for q in (l.saturating_sub(2)..n.saturating_sub(2)).rev() {
            let h = hash3(self.hist[q], self.hist[q + 1], self.hist[q + 2]);
            let b = &mut self.head[h].0;
            b.copy_within(1..RING, 0);
            b[RING - 1] = self.prev[q];
            self.prev[q] = -1;
        }
        if !self.frozen {
            for &b in &self.hist[l..n] {
                self.counts[b as usize] -= 1;
            }
            self.total = u.total;
            self.max_count = u.max_count;
            self.refresh_literals();
        }
        self.hist.truncate(l);
        self.prev.truncate(l);
        self.state = u.state;
    }

    #[inline]
    fn lit_cost(&self, b: u8) -> f32 {
        self.lit[b as usize]
    }

    #[inline]
    fn len_cost(&self, len: usize) -> f32 {
        self.len[len]
    }

    /// A lower bound on [`cost`](Self::cost) for any `len`-byte candidate that cannot continue
    /// the previous block's match: the cheapest cover of `len` bytes by the cheapest literal and
    /// repeat-offset matches (every other token costs more).
    pub fn min_cost(&self, len: usize) -> f32 {
        self.rem[len]
    }

    /// Whether `cand` could start by continuing the previous block's match (a 1-bit token),
    /// which [`min_cost`](Self::min_cost) does not bound.
    #[inline]
    pub fn may_continue(&self, cand: &[u8]) -> bool {
        self.continue_byte() == Some(cand[0])
    }

    /// The first byte a candidate needs to continue the previous block's match, if any can.
    #[inline]
    pub fn continue_byte(&self) -> Option<u8> {
        let r = self.state.reps[0];
        (self.state.tail_match && r > 0 && r <= self.hist.len()).then(|| self.hist[self.hist.len() - r])
    }

    /// Estimated bits to code `cand` after the current history, and the parser state after it.
    pub fn cost(&self, cand: &[u8]) -> (f32, LzState) {
        self.cost_until(cand, f32::INFINITY).unwrap()
    }

    /// [`cost`](Self::cost), or `None` as soon as the bits so far exceed `stop` (bits only
    /// grow along the parse, so the full cost would too).
    pub fn cost_until(&self, cand: &[u8], stop: f32) -> Option<(f32, LzState)> {
        let hist = &self.hist[..];
        let hl = hist.len();
        let at = |i: usize| if i < hl { hist[i] } else { cand[i - hl] };
        // Length of the match between absolute position `src` (history, or earlier in the
        // candidate) and candidate position `pos`, up to `max`.
        let match_len = |src: usize, pos: usize, max: usize| {
            let mut k = 0;
            if src < hl {
                let lim = max.min(hl - src);
                let (h, c) = (&hist[src..src + lim], &cand[pos..pos + lim]);
                while k < lim && h[k] == c[k] {
                    k += 1;
                }
                if k < lim {
                    return k;
                }
            }
            // The source has run into the candidate itself (src + k >= hl from here on).
            while k < max && cand[src + k - hl] == cand[pos + k] {
                k += 1;
            }
            k
        };
        let rep_of = |reps: &[usize; 3], off: usize| reps.iter().position(|&r| r == off);
        // Every position's bucket is known up front: start loading them all. The table (512 KiB) is
        // larger than L1 and the parse visits one bucket per position, so the loads overlap instead
        // of stalling one by one. It pays only where the table falls out of L2: a cloud A/B on a
        // Xeon 6975P-C (2 MB L2) measured 1.00-1.01x on BC7, BC1 and ASTC RDO (DEADENDS.md).
        #[cfg(target_arch = "x86_64")]
        for w in cand.windows(3) {
            let h = hash3(w[0], w[1], w[2]);
            // SAFETY: a prefetch is only a hint; `h` is in bounds of `head` anyway.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(self.head.as_ptr().add(h).cast());
            };
        }
        let mut bits = 0.0;
        let mut reps = self.state.reps;
        let mut tail = false;
        let mut pos = 0;
        while pos < cand.len() {
            let abs = hl + pos;
            let max = cand.len() - pos;
            // (len, offset, repeat-offset index)
            let mut best: (usize, usize, Option<usize>) = (0, 0, None);
            for (ri, &r) in reps.iter().enumerate() {
                // Cheap rejections first: this runs at every byte position.
                if r == 0 || r > abs || at(abs - r) != cand[pos] || reps[..ri].contains(&r) {
                    continue;
                }
                let l = match_len(abs - r, pos, max);
                let continuing = ri == 0 && pos == 0 && self.state.tail_match;
                if (l >= 3 || (continuing && l > 0)) && l > best.0 {
                    best = (l, r, Some(ri));
                }
            }
            if pos + 3 <= cand.len() {
                let h = hash3(cand[pos], cand[pos + 1], cand[pos + 2]);
                for &q in &self.head[h].0[..self.depth] {
                    if q < 0 {
                        break;
                    }
                    let qs = q as usize;
                    let off = abs - qs;
                    if off > self.window {
                        break;
                    }
                    // Only a match of `need` bytes can replace the best one: check its last
                    // byte first (an exact, cheap rejection).
                    let need = best.0 + usize::from(best.2.is_some()) + 1;
                    if need <= max && at(qs + need - 1) == cand[pos + need - 1] {
                        let l = match_len(qs, pos, max);
                        if l >= need {
                            best = (l, off, rep_of(&reps, off));
                        }
                    }
                    if best.0 == max {
                        break; // nothing can beat a match to the end
                    }
                }
                let hint = self.hint;
                if hint > self.window && hint <= abs && !reps.contains(&hint) {
                    let need = best.0 + usize::from(best.2.is_some()) + 1;
                    if need <= max && at(abs - hint + need - 1) == cand[pos + need - 1] {
                        let l = match_len(abs - hint, pos, max);
                        if l >= need {
                            best = (l, hint, None);
                        }
                    }
                }
                // Matches inside the candidate itself (e.g. BC5's G half repeating its R half).
                // The candidate is not in the hash chains, so scan its earlier bytes directly.
                for src in 0..pos {
                    let need = best.0 + usize::from(best.2.is_some()) + 1;
                    if need > max {
                        break;
                    }
                    if cand[src + need - 1] != cand[pos + need - 1] {
                        continue;
                    }
                    let l = match_len(hl + src, pos, max);
                    if l >= need {
                        let off = pos - src;
                        best = (l, off, rep_of(&reps, off));
                    }
                }
            }
            let continuing = pos == 0 && best.2 == Some(0) && self.state.tail_match;
            if best.0 >= 3 || (continuing && best.0 > 0) {
                bits += if continuing {
                    1.0 // continues the previous block's match
                } else {
                    match best.2 {
                        Some(0) => 3.0 + self.len_cost(best.0),
                        Some(_) => 4.0 + self.len_cost(best.0),
                        None => {
                            6.0 + self
                                .off_log2
                                .get(best.1)
                                .copied()
                                .unwrap_or_else(|| (best.1 as f32).log2())
                                + self.len_cost(best.0)
                        }
                    }
                };
                reps = match best.2 {
                    Some(0) => reps,
                    Some(1) => [reps[1], reps[0], reps[2]],
                    Some(_) => [reps[2], reps[0], reps[1]],
                    None => [best.1, reps[0], reps[1]],
                };
                pos += best.0;
                tail = pos == cand.len();
            } else {
                bits += self.lit_cost(cand[pos]);
                pos += 1;
                tail = false;
            }
            // The rest can't cost less than `rem` (no continuation past the first token).
            if bits + self.rem[cand.len() - pos] > stop {
                return None;
            }
        }
        Some((bits, LzState { reps, tail_match: tail }))
    }
}

// ---------------------------------------------------------------------------------------------
// Candidate generation
// ---------------------------------------------------------------------------------------------

/// The bits above which a candidate with distortion `dist` cannot beat `best` at `lambda` (with
/// slack for the f32/f64 rounding, so it never cuts a winner short).
#[inline]
pub(crate) fn bit_budget(best: f64, dist: f64, lambda: f64) -> f32 {
    ((best - dist) / lambda * (1.0 + 1e-6) + 1e-3) as f32
}

/// Byte spans (start, length) of an 8-byte BC1/BC4 block (or BC5 half) to try copying from the
/// same position of a previous block: every span of 3-7 bytes (the whole block is tried anyway),
/// as bc7enc_rdo's ERT does. The rest of the block keeps its base bytes.
const BC4_SPANS: [(usize, usize); 20] = {
    let mut out = [(0usize, 0usize); 20];
    let mut n = 0;
    let mut len = 7;
    while len >= 3 {
        let mut k = 0;
        while k + len <= 8 {
            out[n] = (k, len);
            n += 1;
            k += 1;
        }
        len -= 1;
    }
    out
};

/// Byte spans (start, length) of a 16-byte BC7 block to try copying from a previous block.
const BC7_SPANS: &[(usize, usize)] = &[
    (0, 8),
    (8, 8),
    (0, 6),
    (0, 12),
    (4, 12),
    (2, 14),
    (6, 10),
    (10, 6),
    (12, 4),
    (4, 8),
];

/// BC7 base and previous block unpacked, and the previous block decoded: kept per final block of
/// a chunk so each is unpacked and decoded once rather than once per block that looks back at it.
#[derive(Clone, Copy)]
struct Bc7Pair<'a> {
    base: &'a bc7::Bc7Block,
    prev: &'a bc7::Bc7Block,
    prev_dec: &'a Block,
}

/// Final BC7 blocks of a chunk, unpacked and decoded (None for other formats).
fn unpack_final(format: Format, raw: &[u8; 16]) -> Option<(bc7::Bc7Block, Block)> {
    if format != Format::Bc7 {
        return None;
    }
    let u = bc7::unpack(raw)?;
    let mut d = [[0u8; 4]; 16];
    format.decode_block(raw, &mut d);
    Some((u, d))
}

/// Per-channel sums over a block's texels.
fn channel_sums(b: &Block) -> [i32; 4] {
    let mut t = [0i32; 4];
    for px in b {
        for c in 0..4 {
            t[c] += i32::from(px[c]);
        }
    }
    t
}

/// Marks a candidate whose error [`candidates`] did not compute.
const UNKNOWN: u64 = u64::MAX;

/// BC7: previous blocks (by distance, plus the one above) whose whole layout (mode, partition,
/// indices) is tried with this block's endpoints when it differs from the base's. Farther ones
/// rarely win (Kodak subset vs Oodle 2.9.16: 0.3% of the 0.4% fewer bits unlimited would give,
/// at a quarter more RDO time at λ 1).
const CROSS_BACK: usize = 8;

/// Candidate blocks for `base` built from `prev`, each with its weighted squared error when
/// generating it already gave that ([`UNKNOWN`] otherwise). Candidates whose error is known to
/// exceed `bound` may be left out.
#[expect(
    clippy::too_many_arguments,
    reason = "hot inner helper; a context struct would only rename the arguments"
)]
fn candidates(
    format: Format,
    base: &[u8; 16],
    prev: &[u8; 16],
    src: &Block,
    w: &[u32; 4],
    reduce_entropy: bool,
    spans: bool,
    cross: bool,
    fields: &mut FieldsSeen,
    bound: u64,
    unpacked: Option<Bc7Pair>,
    base_half: [u64; 2],
    out: &mut Vec<([u8; 16], u64)>,
) {
    let n = format.block_bytes();
    let mut full = [0u8; 16];
    full[..n].copy_from_slice(&prev[..n]);
    // BC4/BC5 with the usual weights: candidate errors come out of generating them (exact, or
    // some value above `bound`), as sums of half errors.
    let exact = match format {
        Format::Bc3 => true,
        Format::Bc4 => w[1..] == [0, 0, 0],
        Format::Bc5 => w[2..] == [0, 0],
        _ => false,
    };
    let halves = if matches!(format, Format::Bc3 | Format::Bc5) {
        2
    } else {
        1
    };
    let mut copy_err = [0u64; 2];
    // A half an earlier previous block already had only regenerates candidates already made
    // (copying it, its endpoints, its indices, its spans): those are skipped.
    let mut half_new = [true; 2];
    if exact {
        for h in 0..halves {
            let r = h * 8..h * 8 + 8;
            // The bound only shrinks over a block's search, so a stored error above an earlier
            // bound is still above the current one.
            let ((_, _, e), new) = fields.halves[h].get_or_insert(field_key(&prev[r.clone()]), || {
                ([0; 8], false, half_sse(format, h, &prev[r], src, w, bound))
            });
            copy_err[h] = e;
            half_new[h] = new;
        }
    }
    let full_err = if exact {
        copy_err[0] + copy_err[1]
    } else {
        unpacked.map_or(UNKNOWN, |u| block_sse(src, u.prev_dec, w))
    };
    out.push((full, full_err));
    match format {
        Format::Bc1 => {
            if fields.endpoints.insert(field_key(&prev[..4])) {
                let mut e = *base;
                e[..4].copy_from_slice(&prev[..4]);
                let mut c = [0u8; 16];
                let (r, err) = bc1::reindex_err(&e[..8], src, w);
                c[..8].copy_from_slice(&r);
                // block_err scores BC1 by RGB alone when alpha is unweighted, as reindex does.
                out.push((c, if w[3] == 0 { err } else { UNKNOWN }));
            }
            if fields.indices.insert(field_key(&prev[4..8])) {
                let mut ix = *base;
                ix[4..8].copy_from_slice(&prev[4..8]);
                if let Some(r) = bc1::refit(&ix[..8], src) {
                    let mut c = [0u8; 16];
                    c[..8].copy_from_slice(&r);
                    out.push((c, UNKNOWN));
                }
            }
            // Partial spans, copied as is.
            for &(k, len) in if spans { &BC4_SPANS[..] } else { &[] } {
                if base[k..k + len] != prev[k..k + len] {
                    let mut c = *base;
                    c[k..k + len].copy_from_slice(&prev[k..k + len]);
                    out.push((c, UNKNOWN));
                }
            }
        }
        Format::Bc3 => {
            // Alpha half (BC4 on channel 3), then color half (4-color BC1), each with base's
            // other half: the half copied, prev's endpoints re-indexed and prev's indices with
            // refit endpoints, memoized by field value like BC5's.
            let va = bc4::channel(src, 3);
            let mut push = |h: usize, val: &[u8], err: u64| {
                let mut c = *base;
                c[h * 8..h * 8 + 8].copy_from_slice(val);
                out.push((c, err.saturating_add(base_half[1 - h])));
            };
            for h in 0..2 {
                if half_new[h] {
                    push(h, &prev[h * 8..h * 8 + 8], copy_err[h]);
                }
            }
            let ek = u64::from(prev[0]) << 8 | u64::from(prev[1]);
            let ((val, _, err), new) = fields.endpoints.get_or_insert(ek, || {
                let mut e = [0u8; 8];
                e.copy_from_slice(&base[..8]);
                e[..2].copy_from_slice(&prev[..2]);
                let (val, err) = bc4::reindex_channel_err(&e, &va);
                (val, true, err * u64::from(w[3]))
            });
            if new {
                push(0, &val, err);
            }
            let ik = u64::from_le_bytes([prev[2], prev[3], prev[4], prev[5], prev[6], prev[7], 0, 0]);
            let ((val, ok, err), new) = fields.indices.get_or_insert(ik, || {
                let mut ix = [0u8; 8];
                ix.copy_from_slice(&base[..8]);
                ix[2..].copy_from_slice(&prev[2..8]);
                match bc4::refit_channel(&ix, &va) {
                    Some(rf) => (rf, true, half_sse(format, 0, &rf, src, w, u64::MAX)),
                    None => (ix, false, 0),
                }
            });
            if new && ok {
                push(0, &val, err);
            }
            let ek = 1 << 56 | u64::from(u32::from_le_bytes([prev[8], prev[9], prev[10], prev[11]]));
            let ((val, _, err), new) = fields.endpoints.get_or_insert(ek, || {
                let mut e = [0u8; 8];
                e.copy_from_slice(&base[8..]);
                e[..4].copy_from_slice(&prev[8..12]);
                let (val, err) = bc1::reindex_four_err(&e, src, w);
                (val, true, err)
            });
            if new {
                push(1, &val, err);
            }
            let ik = 1 << 56 | u64::from(u32::from_le_bytes([prev[12], prev[13], prev[14], prev[15]]));
            let ((val, ok, err), new) = fields.indices.get_or_insert(ik, || {
                let mut ix = [0u8; 8];
                ix.copy_from_slice(&base[8..]);
                ix[4..].copy_from_slice(&prev[12..16]);
                match bc1::refit(&ix, src) {
                    Some(rf) => (rf, true, half_sse(format, 1, &rf, src, w, u64::MAX)),
                    None => (ix, false, 0),
                }
            });
            if new && ok {
                push(1, &val, err);
            }
            out.retain(|&(_, e)| e <= bound);
        }
        Format::Bc4 | Format::Bc5 => {
            let first = out.len();
            let v = [bc4::channel(src, 0), bc4::channel(src, 1)];
            let known = |e: u64| if exact { e } else { UNKNOWN };
            // Per half: prev's endpoints re-indexed, and prev's indices with refit endpoints.
            // Both depend only on that field of prev (base and the source are fixed for the
            // block), so they are memoized by field value with their errors; a field an earlier
            // previous block already had would give the same candidate again, so that one is not
            // re-pushed.
            let mut reindexed = [[0u8; 8]; 2];
            let mut refit = [[0u8; 8]; 2];
            let mut re_err = [0u64; 2];
            let mut re_done = [true; 2];
            let mut rf_err = [0u64; 2];
            let lazy = exact && (format == Format::Bc4 || v[0] != v[1]);
            // Endpoints from prev with indices re-chosen for the source, and its error.
            let reindex = |h: usize| {
                let mut e = [0u8; 8];
                e.copy_from_slice(&base[h * 8..h * 8 + 8]);
                e[..2].copy_from_slice(&prev[h * 8..h * 8 + 2]);
                let (val, err) = bc4::reindex_channel_err(&e, &v[h]);
                (val, err * u64::from(w[h]))
            };
            for h in 0..halves {
                let r = h * 8..h * 8 + 8;
                let other = base_half[1 - h];
                // Copy the whole half.
                if half_new[h] {
                    let mut c = *base;
                    c[r.clone()].copy_from_slice(&prev[r.clone()]);
                    out.push((c, known(copy_err[h] + other)));
                }
                // Endpoints from prev, indices re-chosen.
                let ek = (h as u64) << 56 | u64::from(prev[h * 8]) << 8 | u64::from(prev[h * 8 + 1]);
                let ((val, done, err), new) = fields.endpoints.get_or_insert(ek, || {
                    // 8-value mode puts every palette value between the endpoints: when the
                    // distance to that interval alone already loses, the re-index is put off
                    // (flag false, the bound as its error) until a combined candidate needs it.
                    // Not with mirroring, which uses every candidate's bytes.
                    let (e0, e1) = (prev[h * 8], prev[h * 8 + 1]);
                    if lazy && e0 > e1 {
                        let lb = u64::from(w[h]) * interval_sse(&v[h], e1, e0);
                        if lb + other > bound {
                            return ([0; 8], false, lb);
                        }
                    }
                    let (val, err) = reindex(h);
                    (val, true, err)
                });
                reindexed[h] = val;
                re_err[h] = err;
                re_done[h] = done;
                if new && done {
                    let mut c = *base;
                    c[r.clone()].copy_from_slice(&val);
                    out.push((c, known(err + other)));
                }
                // Indices from prev, endpoints refit (when the fit fails, the half keeps
                // base's endpoints with prev's indices for the combined candidate below).
                let mut ik = 0u64;
                for &b in &prev[h * 8 + 2..h * 8 + 8] {
                    ik = ik << 8 | u64::from(b);
                }
                ik |= (h as u64) << 56;
                let ((val, ok, err), new) = fields.indices.get_or_insert(ik, || {
                    let mut ix = [0u8; 8];
                    ix.copy_from_slice(&base[r.clone()]);
                    ix[2..].copy_from_slice(&prev[h * 8 + 2..h * 8 + 8]);
                    let (val, ok) = match bc4::refit_channel(&ix, &v[h]) {
                        Some(rf) => (rf, true),
                        None => (ix, false),
                    };
                    let err = if exact {
                        bc4::sse_bounded(&val, src, h, w[h], u64::MAX)
                    } else {
                        0
                    };
                    (val, ok, err)
                });
                refit[h] = val;
                rf_err[h] = err;
                if new && ok {
                    let mut c = *base;
                    c[r.clone()].copy_from_slice(&val);
                    out.push((c, known(err + other)));
                }
                // Partial spans, copied as is.
                for &(k, len) in if spans && half_new[h] { &BC4_SPANS[..] } else { &[] } {
                    let (a, b) = (h * 8 + k, h * 8 + k + len);
                    if base[a..b] != prev[a..b] {
                        let mut c = *base;
                        c[a..b].copy_from_slice(&prev[a..b]);
                        out.push((c, UNKNOWN));
                    }
                }
            }
            if format == Format::Bc5 {
                // Edit both halves the same way, so blocks whose halves already agree stay
                // self-similar (Zstd matches the G half against the R half).
                for h in 0..2 {
                    if !re_done[h] && re_err[0] + re_err[1] <= bound {
                        (reindexed[h], re_err[h]) = reindex(h);
                        re_done[h] = true;
                    }
                }
                let mut e = *base;
                let mut ix = *base;
                for h in 0..2 {
                    let r = h * 8..h * 8 + 8;
                    e[r.clone()].copy_from_slice(&reindexed[h]);
                    ix[r].copy_from_slice(&refit[h]);
                }
                if re_done == [true, true] {
                    out.push((e, known(re_err[0] + re_err[1])));
                }
                out.push((ix, known(rf_err[0] + rf_err[1])));
                // Identical source channels: mirror the R half into the G half.
                if v[0] == v[1] {
                    let end = out.len();
                    for k in first..end {
                        let mut c = out[k].0;
                        let (lo, hi) = c.split_at_mut(8);
                        hi.copy_from_slice(lo);
                        out.push((c, UNKNOWN));
                    }
                }
            }
            if exact {
                // Known to lose: leave them out (after mirroring, which may still help them).
                out.retain(|&(_, e)| e == UNKNOWN || e <= bound);
            }
        }
        // No candidates: BC6H errors are not on the 8-bit scale, and the pipeline never runs this
        // RDO for it.
        Format::Bc6h | Format::Bc6hSf16 => {}
        // `optimize_with_alt` refuses ASTC, whose blocks are not 4x4, and ETC1S. UASTC's chunks go to its own
        // pass.
        crate::format::astc!() | Format::Uastc | Format::Etc1s => unreachable!("{format} has its own RDO"),
        Format::Etc2Rgb
        | Format::Etc2Rgba
        | Format::Etc2RgbA1
        | Format::EacR11
        | Format::EacRg11
        | Format::EacR11Snorm
        | Format::EacRg11Snorm => {
            // Per 8-byte half, with base's other half: ETC2 color takes prev's colors with the
            // selectors re-chosen and prev's selectors with base's mode refit; EAC takes prev's
            // base, multiplier and table re-indexed and prev's indices refit. Each is memoized by
            // the field's value; two-half formats also copy each half whole.
            let parts: &[(usize, Option<usize>)] = match format {
                Format::Etc2Rgb | Format::Etc2RgbA1 => &[(0, None)],
                Format::Etc2Rgba => &[(0, Some(3)), (8, None)],
                Format::EacR11 | Format::EacR11Snorm => &[(0, Some(0))],
                _ => &[(0, Some(0)), (8, Some(1))],
            };
            let kind = match format {
                Format::EacR11Snorm | Format::EacRg11Snorm => eac::Kind::R11Snorm,
                Format::EacR11 | Format::EacRg11 => eac::Kind::R11,
                _ => eac::Kind::A8,
            };
            for (h, &(o, chan)) in parts.iter().enumerate() {
                let r = o..o + 8;
                let tag = (h as u64) << 56;
                let mut push = |val: &[u8], err: u64| {
                    let mut c = *base;
                    c[o..o + 8].copy_from_slice(val);
                    if c != *base {
                        out.push((c, err));
                    }
                };
                if parts.len() > 1 && fields.halves[h].insert(field_key(&prev[r.clone()])) {
                    push(&prev[r.clone()], UNKNOWN);
                }
                match chan {
                    // A1 blocks are re-chosen with the punch-through rules; refits would make
                    // individual-mode blocks, which A1 reads as punch-through.
                    None if format == Format::Etc2RgbA1 => {
                        if fields.endpoints.insert(tag | field_key(&prev[o..o + 4]))
                            && let Some(v) = etc::reselect_a1(&prev[r.clone()], src, w)
                        {
                            push(&v, UNKNOWN);
                        }
                    }
                    None => {
                        // Re-choosing the selectors or refitting the colors yields the color
                        // error: add the alpha term (ETC2 RGB decodes alpha 255; RGBA8 keeps
                        // base's alpha half).
                        let alpha = || {
                            if parts.len() > 1 {
                                base_half[0]
                            } else {
                                u64::from(w[3]) * src.iter().map(|t| u64::from(255 - t[3]).pow(2)).sum::<u64>()
                            }
                        };
                        if fields.endpoints.insert(tag | field_key(&prev[o..o + 4]))
                            && let Some((v, e)) = etc::reselect_err(&prev[r.clone()], src, w)
                        {
                            push(&v, e + alpha());
                        }
                        if etc::mode(&prev[r.clone()]) != etc::Mode::Planar
                            && fields.indices.insert(tag | field_key(&prev[o + 4..o + 8]))
                        {
                            if w[..3] != [1, 1, 1] {
                                if let Some(v) = etc::refit_selectors(&base[r.clone()], &prev[o + 4..o + 8], src) {
                                    push(&v, UNKNOWN);
                                }
                            } else if let Some((v, e)) =
                                etc::refit_selectors_err(&base[r.clone()], &prev[o + 4..o + 8], src)
                            {
                                push(&v, u64::from(e) + alpha());
                            }
                        }
                    }
                    Some(c) => {
                        let v = bc4::channel(src, c);
                        if fields.endpoints.insert(tag | field_key(&prev[o..o + 2])) {
                            push(&eac::reindex(&prev[r.clone()], &v, kind), UNKNOWN);
                        }
                        if fields.indices.insert(tag | field_key(&prev[o + 2..o + 8])) {
                            push(&eac::refit(&prev[o + 2..o + 8], &v, kind), UNKNOWN);
                        }
                    }
                }
            }
        }
        Format::Bc7 => {
            // Far back-references get only the endpoints re-indexed besides the whole-block copy
            // and the index copy below: the raw endpoint copy and the spans rarely win there
            // (dropping the raw copy: same polyhaven-test BD-rate, about 0.8x the time).
            // Spans within the first 8 bytes (copy and re-index) depend only on those bytes of
            // prev, and the index copy only on prev's indices: when an earlier previous block
            // had the same bytes, the candidates were already tried.
            for &(k, len) in if spans { BC7_SPANS } else { &BC7_SPANS[..1] } {
                let memo = match (k, len) {
                    (0, 8) => Some(&mut fields.endpoints),
                    (0, 6) => Some(&mut fields.spans),
                    _ => None,
                };
                if let Some(m) = memo
                    && !m.insert(field_key(&prev[k..k + len]))
                {
                    continue;
                }
                let mut c = *base;
                c[k..k + len].copy_from_slice(&prev[k..k + len]);
                if spans {
                    out.push((c, UNKNOWN));
                }
                if k + len <= 9 {
                    // Re-indexing yields the error too; past `bound` it would be rejected.
                    if let Some(r) = bc7::reindex_bounded(&c, src, w, bound, &mut fields.seg) {
                        out.push(r);
                    }
                }
            }
            if let Some(u) = unpacked {
                match bc7::index_key(u.base, u.prev) {
                    Some(key) => {
                        // Refits that can't come within the bound would be rejected: skipped
                        // (the bound only shrinks, so a repeat of the key stays skipped).
                        if fields.indices.insert(key)
                            && !bc7::refit_exceeds(u.base.mode, u.base.partition, &u.prev.idx, src, w, bound)
                        {
                            let r = bc7::with_indices(u.base, &u.prev.idx, src, w, reduce_entropy);
                            out.push((r, UNKNOWN));
                        }
                    }
                    // A different mode or partition: take prev's whole layout instead.
                    None if cross
                        && bc7::layout_key(u.prev).is_some_and(|key| fields.indices.insert(key))
                        && !bc7::refit_exceeds(u.prev.mode, u.prev.partition, &u.prev.idx, src, w, bound) =>
                    {
                        let r = bc7::with_layout(u.prev, src, w, reduce_entropy);
                        out.push((r, UNKNOWN));
                    }
                    None => {}
                }
            }
        }
    }
}

/// Weighted SSE of `raw` against `src`. BC1/BC4/BC5 use fused kernels that may stop once the sum
/// passes `bound` (the result is then some value above `bound`); otherwise the result is exact.
#[inline]
fn block_err(
    format: Format,
    raw: &[u8],
    src: &Block,
    w: &[u32; 4],
    bound: u64,
    base: (&[u8; 16], [u64; 2]),
    dec: &mut Block,
) -> u64 {
    match format {
        Format::Bc1 if w[3] == 0 => bc1::sse_bounded(raw, src, [w[0], w[1], w[2]], bound),
        Format::Bc4 if w[1..] == [0, 0, 0] => bc4::sse_bounded(&raw[..8], src, 0, w[0], bound),
        // A color half a 4-color decoder reads differently is never a candidate.
        Format::Bc3 if !bc1::is_four_safe(&raw[8..16]) => u64::MAX,
        Format::Bc3 | Format::Bc5 if format == Format::Bc3 || w[2..] == [0, 0] => {
            // Most candidates keep one half of the base block: reuse its error.
            let half = |h: usize, bound: u64| {
                let r = h * 8..h * 8 + 8;
                if raw[r.clone()] == base.0[r.clone()] {
                    base.1[h]
                } else {
                    half_sse(format, h, &raw[r], src, w, bound)
                }
            };
            let e = half(0, bound);
            if e > bound { e } else { e + half(1, bound - e) }
        }
        Format::Etc2Rgb | Format::Etc2RgbA1 => etc::sse(raw, src, w, format == Format::Etc2RgbA1),
        Format::EacR11 | Format::EacR11Snorm => etc_half_sse(format, 0, raw, src, w),
        Format::Etc2Rgba | Format::EacRg11 | Format::EacRg11Snorm => {
            // A candidate keeps one 8-byte half of the base block, or both: reuse its error.
            let half = |h: usize| {
                let r = h * 8..h * 8 + 8;
                if raw[r.clone()] == base.0[r.clone()] {
                    base.1[h]
                } else {
                    etc_half_sse(format, h, &raw[r], src, w)
                }
            };
            let e = half(0);
            if e > bound { e } else { e + half(1) }
        }
        _ => {
            format.decode_block(raw, dec);
            block_sse(src, dec, w)
        }
    }
}

/// Per-half errors of a BC3/BC5 base block, which [`block_err`] reuses for candidates that keep
/// a half of it (zero for other formats, where they are unused).
fn base_half_err(format: Format, base: &[u8; 16], src: &Block, w: &[u32; 4]) -> [u64; 2] {
    if format == Format::Bc3 || (format == Format::Bc5 && w[2..] == [0, 0]) {
        [0, 1].map(|h| half_sse(format, h, &base[h * 8..h * 8 + 8], src, w, u64::MAX))
    } else if matches!(format, Format::Etc2Rgba | Format::EacRg11 | Format::EacRg11Snorm) {
        [0, 1].map(|h| etc_half_sse(format, h, &base[h * 8..h * 8 + 8], src, w))
    } else {
        [0; 2]
    }
}

/// Weighted SSE of half `h` (8 bytes) of an ETC2 RGBA8 or EAC block, as parts of the decoded
/// block's [`block_sse`] that sum to it: ETC2 RGBA8's alpha (A by `w[3]`) and color (R, G, B);
/// EAC RG11's red (with the constant blue 0 and alpha 255 terms) and green; EAC R11's whole
/// block (red replicated to R, G, B, alpha 255).
fn etc_half_sse(format: Format, h: usize, raw: &[u8], src: &Block, w: &[u32; 4]) -> u64 {
    let w64 = w.map(u64::from);
    let d = |x: u8, y: u8| u64::from(x.abs_diff(y)).pow(2);
    match (format, h) {
        (Format::Etc2Rgba, 0) => {
            let a = eac::decode_a8(raw);
            w64[3] * (0..16).map(|i| d(a[i], src[i][3])).sum::<u64>()
        }
        (Format::Etc2Rgba, _) => etc::sse(raw, src, &[w[0], w[1], w[2], 0], false),
        _ => {
            let kind = if format.is_signed() {
                eac::Kind::R11Snorm
            } else {
                eac::Kind::R11
            };
            let v = eac::decode_u8(raw, kind);
            let it = src.iter().zip(v);
            match (format, h) {
                (Format::EacR11 | Format::EacR11Snorm, _) => it
                    .map(|(t, v)| {
                        w64[0] * d(v, t[0]) + w64[1] * d(v, t[1]) + w64[2] * d(v, t[2]) + w64[3] * d(255, t[3])
                    })
                    .sum(),
                (_, 0) => it
                    .map(|(t, v)| w64[0] * d(v, t[0]) + w64[2] * d(0, t[2]) + w64[3] * d(255, t[3]))
                    .sum(),
                _ => w64[1] * it.map(|(t, v)| d(v, t[1])).sum::<u64>(),
            }
        }
    }
}

/// Weighted SSE of half `h` (8 bytes) of a BC3 or BC5 block: BC3's BC4 alpha and 4-color BC1
/// color halves, BC5's red and green BC4 halves. May stop past `bound` like [`block_err`].
#[inline]
fn half_sse(format: Format, h: usize, raw: &[u8], src: &Block, w: &[u32; 4], bound: u64) -> u64 {
    match (format, h) {
        (Format::Bc3, 0) => bc4::sse_bounded(raw, src, 3, w[3], bound),
        (Format::Bc3, _) => bc1::sse_bounded(raw, src, [w[0], w[1], w[2]], bound),
        _ => bc4::sse_bounded(raw, src, h, w[h], bound),
    }
}

/// Set of candidate blocks already evaluated for the current block: open addressing over a
/// fixed table, entries tagged with a generation so clearing is O(1). Far cheaper than a decode.
struct Seen {
    keys: Vec<[u8; 16]>,
    tags: Vec<u32>,
    generation: u32,
    bits: u32,
}

impl Seen {
    /// A table for up to about `n` keys (kept at most half full).
    fn new(n: usize) -> Self {
        let slots = (2 * n).next_power_of_two().max(64);
        Self {
            keys: vec![[0; 16]; slots],
            tags: vec![0; slots],
            generation: 1,
            bits: slots.trailing_zeros(),
        }
    }

    fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.tags.fill(0);
            self.generation = 1;
        }
    }

    /// Inserts `k`; false if it was already present. When the table is full, reports every key
    /// as new (correct, just no longer skipping).
    fn insert(&mut self, k: &[u8; 16]) -> bool {
        let lo = u64::from_le_bytes(k[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(k[8..].try_into().unwrap());
        let h = (lo ^ hi.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mask = self.keys.len() - 1;
        let mut i = (h >> (64 - self.bits)) as usize;
        for _ in 0..self.keys.len() {
            if self.tags[i] != self.generation {
                self.tags[i] = self.generation;
                self.keys[i] = *k;
                return true;
            }
            if self.keys[i] == *k {
                return false;
            }
            i = (i + 1) & mask;
        }
        true
    }
}

/// Per-block memo of work on one field of a previous block (BC1 endpoints / indices, a BC4
/// half's endpoints / indices, BC7 leading spans / indices): open addressing on a `u64` key,
/// generation-tagged like [`Seen`].
struct Memo {
    keys: Vec<u64>,
    vals: Vec<([u8; 8], bool, u64)>,
    tags: Vec<u32>,
    generation: u32,
    bits: u32,
}

impl Memo {
    fn new(n: usize) -> Self {
        let slots = (2 * n).next_power_of_two().max(64);
        Self {
            keys: vec![0; slots],
            vals: vec![([0; 8], false, 0); slots],
            tags: vec![0; slots],
            generation: 1,
            bits: slots.trailing_zeros(),
        }
    }

    fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.tags.fill(0);
            self.generation = 1;
        }
    }

    /// The value stored for `k`, computing and storing it on first sight; the flag is true when
    /// it was computed now. A full table just computes every time (still correct).
    fn get_or_insert(&mut self, k: u64, f: impl FnOnce() -> ([u8; 8], bool, u64)) -> (([u8; 8], bool, u64), bool) {
        let mask = self.keys.len() - 1;
        let mut i = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - self.bits)) as usize;
        for _ in 0..self.keys.len() {
            if self.tags[i] != self.generation {
                let v = f();
                self.tags[i] = self.generation;
                self.keys[i] = k;
                self.vals[i] = v;
                return (v, true);
            }
            if self.keys[i] == k {
                return (self.vals[i], false);
            }
            i = (i + 1) & mask;
        }
        (f(), true)
    }

    /// True the first time `k` is seen for the current block.
    fn insert(&mut self, k: u64) -> bool {
        self.get_or_insert(k, || ([0; 8], false, 0)).1
    }
}

/// Squared distance of 16 values to the interval `[lo, hi]`.
fn interval_sse(v: &[u8; 16], lo: u8, hi: u8) -> u64 {
    v.iter()
        .map(|&x| {
            let d = u64::from(lo.saturating_sub(x).max(x.saturating_sub(hi)));
            d * d
        })
        .sum()
}

/// Up to 8 bytes as a memo key.
fn field_key(field: &[u8]) -> u64 {
    field.iter().fold(0, |k, &b| k << 8 | u64::from(b))
}

/// Fields of previous blocks already used for the current block. A re-index candidate depends
/// only on a previous block's endpoints and a refit candidate only on its indices, so a field seen
/// before would only regenerate a candidate already evaluated.
struct FieldsSeen {
    endpoints: Memo,
    indices: Memo,
    /// BC7's second memoized span.
    spans: Memo,
    /// BC4/BC5 whole halves (per half), with their copy errors.
    halves: [Memo; 2],
    /// BC7 re-index bound state for the current source block.
    seg: Box<bc7::SegBound>,
}

impl FieldsSeen {
    fn new(n: usize) -> Self {
        // BC5 memoizes both halves.
        Self {
            endpoints: Memo::new(2 * n),
            indices: Memo::new(2 * n),
            spans: Memo::new(n),
            halves: [Memo::new(n), Memo::new(n)],
            seg: Box::new(bc7::SegBound::new(&[[0; 4]; 16], &[1; 4])),
        }
    }

    /// Starts a new source block.
    fn clear(&mut self, src: &Block, w: &[u32; 4], format: Format) {
        if format == Format::Bc7 {
            self.seg.reset(src, w);
        }
        self.endpoints.clear();
        self.indices.clear();
        self.spans.clear();
        self.halves[0].clear();
        self.halves[1].clear();
    }
}

/// Distortion multiplier for smooth blocks: banding on gradients is the most visible RDO artifact.
/// `1 + (smooth_scale - 1) * k² / (k² + std²)` with `k = smooth_std` and `std` the largest channel
/// standard deviation: full weight for flat blocks, half the extra at `k`, a long tail beyond it.
pub(crate) fn smooth_factor(src: &Block, w: &[u32; 4], p: &RdoParams) -> f32 {
    let mut max_std = 0f32;
    for c in 0..4 {
        if w[c] == 0 {
            continue;
        }
        let mean = src.iter().map(|t| t[c] as f32).sum::<f32>() / 16.0;
        let var = src.iter().map(|t| (t[c] as f32 - mean).powi(2)).sum::<f32>() / 16.0;
        max_std = max_std.max(var.sqrt());
    }
    let k2 = p.smooth_std * p.smooth_std;
    1.0 + (p.smooth_scale - 1.0) * k2 / (k2 + max_std * max_std)
}

/// Squared Rec. 709 luma error of `b` against `a`, in units of 10⁻⁸ (fixed-point weights 2126,
/// 7152, 722).
fn luma_sse(a: &Block, b: &Block) -> i64 {
    let mut e = 0i64;
    for t in 0..16 {
        let d = 2126 * (a[t][0] as i64 - b[t][0] as i64)
            + 7152 * (a[t][1] as i64 - b[t][1] as i64)
            + 722 * (a[t][2] as i64 - b[t][2] as i64);
        e += d * d;
    }
    e
}

/// z² floor for [`normal_factor`]: normals within about 14° of the surface plane, or outside the
/// unit disc, weigh as if at that angle.
const NORMAL_Z2_MIN: f32 = 1.0 / 16.0;

/// Distortion multiplier for a block of a normal map stored as X and Y ([`RdoParams::normal_map`]).
/// With Z = sqrt(1 - x² - y²) reconstructed, an error (dx, dy) moves the unit normal by
/// dx² + dy² + (x dx + y dy)² / z² to first order; for uncorrelated channel errors of equal size
/// that is (dx² + dy²) (1 + (x² + y²) / 2z²). Lambert shading averaged over all light directions
/// sees a third of the squared normal error, so this weights the error of the lit output. 1 for a
/// flat normal, growing as normals tilt. `cx` and `cy` are the channels of X and Y: ASTC, UASTC and
/// ETC1S keep Y in alpha.
pub(crate) fn normal_factor(src: &[Rgba], cx: usize, cy: usize, strength: f32) -> f32 {
    let mut s = 0f32;
    for t in src {
        let x = t[cx] as f32 / 127.5 - 1.0;
        let y = t[cy] as f32 / 127.5 - 1.0;
        let r2 = x * x + y * y;
        s += r2 / (2.0 * (1.0 - r2).max(NORMAL_Z2_MIN));
    }
    1.0 + strength * s / src.len() as f32
}

/// Per-block distortion multipliers from neighbourhood smoothness, in the spirit of x264's
/// adaptive quantization and SSIM-optimal RDO (d(1-SSIM)/dSSE ∝ 1/(2σ² + C2) over the windows
/// that cover a texel): `1 + (smooth_scale - 1) * mean_win k² / (k² + σ²)` with
/// `k = smooth_window_std`, over the four 2x2-block (8x8 texel) windows that contain the block
/// (clipped at the surface edges), σ² the largest weighted channel's variance in the window.
/// `None` when the setting is off or the row length unknown (each block then uses
/// [`smooth_factor`]).
pub(crate) fn smooth_map(src: &[Block], w: &[u32; 4], p: &RdoParams) -> Option<Vec<f32>> {
    let row = p.row;
    if p.smooth_window_std <= 0.0 || row == 0 || !src.len().is_multiple_of(row) {
        return None;
    }
    let rows = src.len() / row;
    let chans: Vec<usize> = (0..4).filter(|&c| w[c] > 0).collect();
    // Per block and channel: sums of values and of squares (exact).
    let sums: Vec<[[u32; 2]; 4]> = src
        .iter()
        .map(|b| {
            let mut s = [[0u32; 2]; 4];
            for t in b {
                for c in 0..4 {
                    s[c][0] += t[c] as u32;
                    s[c][1] += t[c] as u32 * t[c] as u32;
                }
            }
            s
        })
        .collect();
    let k2 = (p.smooth_window_std as f64).powi(2);
    // k²/(k²+σ²) of the window whose top-left block is (x, y), x in -1..row, y in -1..rows.
    let term = |x: isize, y: isize| -> f64 {
        let (x0, x1) = (x.max(0) as usize, ((x + 2) as usize).min(row));
        let (y0, y1) = (y.max(0) as usize, ((y + 2) as usize).min(rows));
        let n = (16 * (x1 - x0) * (y1 - y0)) as f64;
        let mut maxv = 0f64;
        for &c in &chans {
            let (mut s1, mut s2) = (0u64, 0u64);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s1 += sums[yy * row + xx][c][0] as u64;
                    s2 += sums[yy * row + xx][c][1] as u64;
                }
            }
            let m = s1 as f64 / n;
            maxv = maxv.max((s2 as f64 / n - m * m).max(0.0));
        }
        k2 / (k2 + maxv)
    };
    let wrow = row + 1;
    let terms: Vec<f64> = (0..(rows + 1) * wrow)
        .map(|k| term((k % wrow) as isize - 1, (k / wrow) as isize - 1))
        .collect();
    Some(
        (0..src.len())
            .map(|i| {
                let (x, y) = (i % row, i / row);
                let t = terms[y * wrow + x]
                    + terms[y * wrow + x + 1]
                    + terms[(y + 1) * wrow + x]
                    + terms[(y + 1) * wrow + x + 1];
                1.0 + (p.smooth_scale - 1.0) * (t / 4.0) as f32
            })
            .collect(),
    )
}

/// Sum of absolute differences of the first `len` bytes (a multiple of 16).
#[inline]
fn sad(a: &[u8; 64], b: &[u8; 64], off: usize, len: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is part of x86_64; loads are unaligned and within the arrays.
        unsafe {
            let mut acc = _mm_setzero_si128();
            for k in (off..off + len).step_by(16) {
                let x = _mm_loadu_si128(a.as_ptr().add(k).cast::<__m128i>());
                let y = _mm_loadu_si128(b.as_ptr().add(k).cast::<__m128i>());
                acc = _mm_add_epi64(acc, _mm_sad_epu8(x, y));
            }
            _mm_cvtsi128_si64(_mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc))) as u32
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a[off..off + len]
            .iter()
            .zip(&b[off..off + len])
            .map(|(x, y)| u32::from(x.abs_diff(*y)))
            .sum()
    }
}

/// Per weighted channel, the block's 16 values scaled to 0..=63 over the block's own range.
/// Weighted channels are packed first, so only the first 16·(weighted channels) bytes are used.
fn shape_sig(b: &Block, w: &[u32; 4]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut slot = 0;
    for c in 0..4 {
        if w[c] == 0 {
            continue;
        }
        let o = slot * 16;
        slot += 1;
        let lo = b.iter().map(|t| t[c]).min().unwrap() as u32;
        let hi = b.iter().map(|t| t[c]).max().unwrap() as u32;
        if hi == lo {
            continue;
        }
        for t in 0..16 {
            out[o + t] = ((b[t][c] as u32 - lo) * 63 / (hi - lo)) as u8;
        }
    }
    out
}

fn pair<'a>(base: Option<&'a bc7::Bc7Block>, prev: Option<&'a (bc7::Bc7Block, Block)>) -> Option<Bc7Pair<'a>> {
    match (base, prev) {
        (Some(base), Some((prev, prev_dec))) => Some(Bc7Pair { base, prev, prev_dec }),
        _ => None,
    }
}

/// Endpoint pairs of a chunk's finished blocks, for the far-endpoint search. Fields are BC1's
/// endpoints or each BC4/BC5 half's. Per position and field: whether it is the latest occurrence
/// of that pair and (BC1) the decoded endpoints, scaled by the square roots of the channel weights
/// so plain distances are weighted errors.
struct FarEndpoints {
    format: Format,
    fields: usize,
    seg: Vec<[f32; 6]>,
    /// BC4/BC5: each field's palette.
    pal: Vec<Pal8>,
    latest: Vec<bool>,
    last: std::collections::HashMap<FieldKey, usize>,
    sw: [f32; 3],
    /// Per pushed field: its key and what it displaced in `last` (position, `latest` flag).
    log: Vec<(FieldKey, Option<(usize, bool)>)>,
}

/// A far endpoint field: its BC5 half (0 otherwise) and its bytes.
type FieldKey = (u8, [u8; 4]);

impl FarEndpoints {
    fn new(format: Format, cap: usize, w: &[u32; 4]) -> Self {
        let fields = if format == Format::Bc5 { 2 } else { 1 };
        Self {
            format,
            fields,
            seg: Vec::with_capacity(if format == Format::Bc1 { cap } else { 0 }),
            pal: Vec::with_capacity(if format == Format::Bc1 { 0 } else { cap * fields }),
            latest: Vec::with_capacity(cap * fields),
            last: std::collections::HashMap::with_capacity(cap * fields),
            sw: [(w[0] as f32).sqrt(), (w[1] as f32).sqrt(), (w[2] as f32).sqrt()],
            log: Vec::new(),
        }
    }

    /// Takes back the last [`push`](Self::push).
    fn pop(&mut self) {
        for h in (0..self.fields).rev() {
            let (k, old) = self.log.pop().unwrap();
            if self.format == Format::Bc1 {
                self.seg.pop();
            } else {
                self.pal.pop();
            }
            self.latest.pop();
            match old {
                Some((o, lv)) => {
                    self.last.insert(k, o);
                    self.latest[o * self.fields + h] = lv;
                }
                None => {
                    self.last.remove(&k);
                }
            }
        }
    }

    fn push(&mut self, i: usize, b: &[u8; 16]) {
        for h in 0..self.fields {
            let (k, valid) = if self.format == Format::Bc1 {
                let c0 = u16::from_le_bytes([b[0], b[1]]);
                let c1 = u16::from_le_bytes([b[2], b[3]]);
                let (a, z) = (bc1::unpack565(c0), bc1::unpack565(c1));
                let mut s = [0f32; 6];
                for c in 0..3 {
                    s[c] = a[c] as f32 * self.sw[c];
                    s[3 + c] = z[c] as f32 * self.sw[c];
                }
                self.seg.push(s);
                // 3-color blocks also have black in their palette: no simple bound, never tried.
                ([b[0], b[1], b[2], b[3]], c0 > c1)
            } else {
                let (e0, e1) = (b[h * 8], b[h * 8 + 1]);
                self.pal.push(if e0 > e1 { Pal8::new(e0, e1) } else { Pal8::default() });
                // 6-value blocks also have 0 and 255: likewise never tried.
                ([e0, e1, 0, 0], e0 > e1)
            };
            let old = self.last.insert((h as u8, k), i).map(|o| {
                let lv = std::mem::replace(&mut self.latest[o * self.fields + h], false);
                (o, lv)
            });
            self.log.push(((h as u8, k), old));
            self.latest.push(valid);
        }
    }

    /// The source block's scaled mean, and the slack for palette rounding: BC1's interpolated
    /// colors are truncated, up to 1 per channel off the segment.
    fn mean(&self, s: &Block) -> ([f32; 3], f32) {
        let mut m = [0f32; 3];
        for px in s {
            for c in 0..3 {
                m[c] += px[c] as f32;
            }
        }
        for c in 0..3 {
            m[c] *= self.sw[c] / 16.0;
        }
        let slack = (self.sw[0] * self.sw[0] + self.sw[1] * self.sw[1] + self.sw[2] * self.sw[2]).sqrt();
        (m, slack)
    }

    /// Lower bound on the error per texel of BC1 position `j`'s endpoints with any indices: the
    /// mean of the chosen palette entries lies on the endpoints' segment, and the error is at least
    /// 16 times the squared distance between the two means. None when not tried.
    fn lower_bound(&self, j: usize, h: usize, m: &[f32; 3], slack: f32) -> Option<f64> {
        let at = j * self.fields + h;
        if !self.latest[at] {
            return None;
        }
        let s = &self.seg[at];
        let ab = [s[3] - s[0], s[4] - s[1], s[5] - s[2]];
        let am = [m[0] - s[0], m[1] - s[1], m[2] - s[2]];
        let ll = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let t = if ll > 0.0 {
            ((am[0] * ab[0] + am[1] * ab[1] + am[2] * ab[2]) / ll).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = [am[0] - t * ab[0], am[1] - t * ab[1], am[2] - t * ab[2]];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let e = (dist - slack).max(0.0) as f64;
        Some(e * e)
    }

    /// `base` with field `h` taking position `j`'s endpoints, indices re-chosen.
    fn candidate(&self, base: &[u8; 16], prev: &[u8; 16], h: usize, s: &Block, w: &[u32; 4]) -> [u8; 16] {
        let mut c = *base;
        if self.format == Format::Bc1 {
            let mut e = *base;
            e[..4].copy_from_slice(&prev[..4]);
            c[..8].copy_from_slice(&bc1::reindex(&e[..8], s, w));
        } else {
            let r = h * 8..h * 8 + 8;
            let mut e = [0u8; 8];
            e.copy_from_slice(&base[r.clone()]);
            e[..2].copy_from_slice(&prev[h * 8..h * 8 + 2]);
            c[r].copy_from_slice(&bc4::reindex_channel(&e, &bc4::channel(s, h)));
        }
        c
    }
}

/// What the BC7 far search reads of the chunk's finished blocks.
struct Far7<'a> {
    fin: &'a [Option<(bc7::Bc7Block, Block)>],
    fin_sums: &'a [[i32; 4]],
    pre: &'a mut Far7Pre,
    far_back: usize,
    w: &'a [u32; 4],
    lambda: f64,
}

/// [`bc7_far`]'s prefilter: the chunk's finished blocks as structure-of-arrays, so one vector
/// pass over the far range drops the previous blocks whose two candidates both lose on a lower
/// bound (about 97% of whole-block copies and 87% of mode-6 re-indexings on Kodak-24 at λ 1).
/// The bounds are those of the exact tests, computed in `f32` with a margin for its rounding, so
/// a dropped candidate would have been rejected anyway.
struct Far7Pre {
    /// Square roots of the channel weights.
    sw: [f32; 4],
    /// Per-channel texel sums of each block's decoding (`1e9` when it does not decode).
    sums: [Vec<f32>; 4],
    /// Mode 6: the endpoints scaled by `sw`, endpoint 1 with P1 clear (bit 64 comes from the
    /// candidate's base). NaN for other modes, which are not re-indexed.
    a: [Vec<f32>; 4],
    b: [Vec<f32>; 4],
    /// Per block of the range last filtered: bit 0, its whole-block copy may pass the bound;
    /// bit 1, its re-indexing may.
    mask: Vec<u8>,
    /// The channel weights, and each mode-6 block's palettes: a head passes the filter for many
    /// later blocks, and re-indexing it then skips building them.
    w: [u32; 4],
    pal6: Vec<Option<bc7::Pal6>>,
    /// Per block: the latest earlier mode-6 block with the same head (low 8 bytes), or
    /// `u32::MAX`; `last` maps each head to its latest block.
    prv: Vec<u32>,
    last: std::collections::HashMap<u64, u32, std::hash::BuildHasherDefault<KeyHasher>>,
    /// The mode-6 blocks of the filtered range whose head no later block of the range has, from
    /// `live[head..]` (in block order; `la`/`lb`: their `a`/`b`). Only those can need a far
    /// re-index: the scan reaches a head's latest block first, and its verdict (and the
    /// endpoints memo) then covers the head's earlier blocks. `live_at`: a block's index into
    /// `live`, or `u32::MAX` once it left; a block that left in the middle (a later twin entered)
    /// stays in `live` with a NaN `la`, which fails the test. `dead` counts those, `entered` is
    /// the end of the range last filtered.
    live: Vec<u32>,
    la: [Vec<f32>; 4],
    lb: [Vec<f32>; 4],
    live_at: Vec<u32>,
    head: usize,
    dead: usize,
    entered: usize,
    /// Per live block of the last filter: whether its re-index may pass (as mask bit 1).
    hit: Vec<u8>,
}

/// Multiply-rotate hashing for `u64` and `u128` keys.
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

/// A set of 16-byte blocks hashed with [`KeyHasher`] instead of SipHash.
pub(crate) type BlockSet = std::collections::HashSet<u128, std::hash::BuildHasherDefault<KeyHasher>>;

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    fn write_u128(&mut self, x: u128) {
        self.write_u64(x as u64);
        self.write_u64((x >> 64) as u64);
    }
}

/// One current block's side of [`Far7Pre::filter`].
struct Far7Query {
    /// The source's per-channel texel sums.
    sums: [f32; 4],
    w: [f32; 4],
    /// Whole-block copies with `sum w (Δ sum)^2` above this lose.
    lb_thr: f32,
    /// The source's mean texel scaled by `sw`.
    mean: [f32; 4],
    /// `sw` where the base's P1 is set, else 0 (added to endpoint 1).
    p1: [f32; 4],
    /// Mode-6 re-indexings whose segment is farther (squared) than this from `mean` lose.
    thr6: f32,
}

impl Far7Pre {
    fn new(w: &[u32; 4], cap: usize) -> Self {
        let v = || std::array::from_fn(|_| Vec::with_capacity(cap));
        Self {
            sw: w.map(|x| (x as f32).sqrt()),
            sums: v(),
            a: v(),
            b: v(),
            mask: Vec::new(),
            w: *w,
            pal6: Vec::with_capacity(cap),
            prv: Vec::with_capacity(cap),
            last: Default::default(),
            live: Vec::new(),
            la: Default::default(),
            lb: Default::default(),
            live_at: Vec::with_capacity(cap),
            head: 0,
            dead: 0,
            entered: 0,
            hit: Vec::new(),
        }
    }

    fn push(&mut self, raw: &[u8; 16], sums: Option<[i32; 4]>) {
        let t = sums.map_or([1e9; 4], |t| t.map(|x| x as f32));
        let ends = bc7::is_mode6(raw).then(|| bc7::mode6_head_endpoints(raw));
        self.pal6.push(bc7::Pal6::new(raw, &self.w));
        let at = self.prv.len() as u32;
        let twin = ends.and_then(|_| self.last.insert(field_key(&raw[..8]), at));
        self.prv.push(twin.unwrap_or(u32::MAX));
        self.live_at.push(u32::MAX);
        for c in 0..4 {
            self.sums[c].push(t[c]);
            let [a, b] = ends.map_or([f32::NAN; 2], |e| [0, 1].map(|k| e[k][c] as f32 * self.sw[c]));
            self.a[c].push(a);
            self.b[c].push(b);
        }
    }

    /// Takes back the last [`push`](Self::push) of `raw` (which no filter has entered yet).
    fn pop(&mut self, raw: &[u8; 16]) {
        debug_assert!(self.entered < self.prv.len());
        self.pal6.pop();
        let twin = self.prv.pop().unwrap();
        if bc7::is_mode6(raw) {
            let k = field_key(&raw[..8]);
            if twin == u32::MAX {
                self.last.remove(&k);
            } else {
                self.last.insert(k, twin);
            }
        }
        self.live_at.pop();
        for c in 0..4 {
            self.sums[c].pop();
            self.a[c].pop();
            self.b[c].pop();
        }
    }

    /// The bounds for source `s` at error bound `bound` (the base's P1 is bit 64 of `base`).
    fn query(&self, s: &Block, w: &[u32; 4], base: &[u8; 16], bound: u64) -> Far7Query {
        let sums = channel_sums(s).map(|x| x as f32);
        // Exact test: floor(S / 16) > bound, i.e. S >= 16 (bound + 1); f32 sums of four
        // products err by well under 1e-5 relative.
        let lb_thr = ((bound as f64 + 1.0) * 16.0 * (1.0 + 1e-5)) as f32;
        // As `SegBound::rejects`: 0.999 * 16 * (d - slack)^2 > bound. The margin covers f32
        // rounding of coordinates up to 255 * sw (relative ~1e-6 after a few operations).
        let slack = 0.5 * f64::from(w.iter().sum::<u32>()).sqrt();
        let big = 255.0 * f64::from(self.sw.iter().fold(0f32, |m, &x| m.max(x)));
        let r = slack + (bound as f64 / (0.999 * 16.0)).sqrt();
        let r = r + 1e-3 + 1e-5 * big + 1e-6 * r;
        let p1 = base[8] & 1 != 0;
        Far7Query {
            sums,
            w: w.map(|x| x as f32),
            lb_thr,
            mean: std::array::from_fn(|c| sums[c] * self.sw[c] / 16.0),
            p1: std::array::from_fn(|c| if p1 { self.sw[c] } else { 0.0 }),
            thr6: (r * r) as f32,
        }
    }

    /// Moves the live range to `lo..hi` (neither end may move back).
    fn advance(&mut self, lo: usize, hi: usize) {
        while self.entered < hi {
            let p = self.entered;
            self.entered += 1;
            if self.a[0][p].is_nan() {
                continue;
            }
            self.live_at[p] = self.live.len() as u32;
            self.live.push(p as u32);
            for c in 0..4 {
                self.la[c].push(self.a[c][p]);
                self.lb[c].push(self.b[c][p]);
            }
            let q = self.prv[p];
            if q != u32::MAX {
                let k = std::mem::replace(&mut self.live_at[q as usize], u32::MAX);
                if k != u32::MAX {
                    self.la[0][k as usize] = f32::NAN;
                    self.dead += 1;
                }
            }
        }
        while self.head < self.live.len() && (self.live[self.head] as usize) < lo {
            let p = self.live[self.head] as usize;
            if self.live_at[p] == u32::MAX {
                self.dead -= 1;
            } else {
                self.live_at[p] = u32::MAX;
            }
            self.head += 1;
        }
        let stale = self.head + self.dead;
        if stale > 64 && stale * 2 > self.live.len() {
            let mut k = 0;
            for r in self.head..self.live.len() {
                let p = self.live[r] as usize;
                if self.live_at[p] as usize != r {
                    continue;
                }
                self.live[k] = p as u32;
                self.live_at[p] = k as u32;
                for c in 0..4 {
                    self.la[c][k] = self.la[c][r];
                    self.lb[c][k] = self.lb[c][r];
                }
                k += 1;
            }
            self.live.truncate(k);
            for c in 0..4 {
                self.la[c].truncate(k);
                self.lb[c].truncate(k);
            }
            self.head = 0;
            self.dead = 0;
        }
    }

    /// Fills `mask` for blocks `lo..hi` (neither end may move back between calls).
    fn filter(&mut self, lo: usize, hi: usize, q: &Far7Query) {
        self.advance(lo, hi);
        self.mask.clear();
        self.mask.resize(hi - lo, 0);
        self.hit.clear();
        self.hit.resize(self.live.len() - self.head, 0);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::level() == crate::simd::Level::Avx2 {
            // SAFETY: AVX2 and FMA were detected.
            unsafe { self.filter_avx2(lo, hi, q) };
            return;
        }
        self.filter_body(lo, hi, q);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn filter_avx2(&mut self, lo: usize, hi: usize, q: &Far7Query) {
        self.filter_body(lo, hi, q);
    }

    /// Branch-free so it vectorizes: the whole-copy test over every block, then the re-index
    /// test over the live blocks (a NaN `la` gives a NaN `d2`, which fails), merged into `mask`.
    #[inline(always)]
    fn filter_body(&mut self, lo: usize, hi: usize, q: &Far7Query) {
        let n = hi - lo;
        let sums: [&[f32]; 4] = std::array::from_fn(|c| &self.sums[c][lo..hi]);
        let mask = &mut self.mask[..n];
        for k in 0..n {
            let mut lb = 0f32;
            for c in 0..4 {
                let d = q.sums[c] - sums[c][k];
                lb += q.w[c] * d * d;
            }
            mask[k] = u8::from(lb <= q.lb_thr);
        }
        let h = self.head;
        let m = self.live.len() - h;
        let a: [&[f32]; 4] = std::array::from_fn(|c| &self.la[c][h..h + m]);
        let b: [&[f32]; 4] = std::array::from_fn(|c| &self.lb[c][h..h + m]);
        let hit = &mut self.hit[..m];
        for k in 0..m {
            let (mut len2, mut dot) = (0f32, 0f32);
            let mut ab = [0f32; 4];
            let mut am = [0f32; 4];
            for c in 0..4 {
                ab[c] = b[c][k] + q.p1[c] - a[c][k];
                am[c] = q.mean[c] - a[c][k];
                len2 += ab[c] * ab[c];
                dot += am[c] * ab[c];
            }
            let t = (dot / len2.max(1e-30)).clamp(0.0, 1.0);
            let mut d2 = 0f32;
            for c in 0..4 {
                let e = am[c] - t * ab[c];
                d2 += e * e;
            }
            hit[k] = u8::from(d2 <= q.thr6) << 1;
        }
        for (&p, &x) in self.live[h..].iter().zip(hit.iter()) {
            mask[p as usize - lo] |= x;
        }
    }
}

/// A candidate's luma error term from its bytes, distortion and decoding (if already decoded).
type LumaPen<'a> = dyn FnMut(&[u8; 16], f64, Option<&Block>) -> f64 + 'a;

/// An 8-value BC4 palette (`e0 > e1`) as [`SortedHalf::sse`] reads it: per boundary between
/// ascending entries m and m + 1 (m = 0..7), the midpoint, the step and whether the two entries'
/// sum is odd.
#[derive(Clone, Copy, Default)]
struct Pal8 {
    e0: u8,
    mid: [u8; 7],
    dq: [u8; 7],
    odd: [u8; 7],
}

impl Pal8 {
    fn new(e0: u8, e1: u8) -> Self {
        let (a, b) = (u32::from(e0), u32::from(e1));
        // The palette ascending: entry m is (m e0 + (7 - m) e1) / 7, truncated.
        let q: [u32; 8] = std::array::from_fn(|m| (m as u32 * a + (7 - m as u32) * b) / 7);
        Self {
            e0,
            // A texel at the midpoint errs the same either way.
            mid: std::array::from_fn(|m| ((q[m] + q[m + 1]) / 2) as u8),
            dq: std::array::from_fn(|m| (q[m + 1] - q[m]) as u8),
            odd: std::array::from_fn(|m| ((q[m] + q[m + 1]) & 1) as u8),
        }
    }
}

/// One channel of a source block, for the exact error of any 8-value BC4 endpoint pair with its
/// best indices in a few operations: each palette entry takes the texels nearer it than its
/// neighbours, a run of the sorted values, so the error is Σx² plus, per entry q with run count
/// n and run sum S, n q² − 2 q S. Summed by parts over the 7 boundaries, each boundary between
/// entries a < b with midpoint v = ⌊(a + b) / 2⌋ takes away (b − a) (r (a + b) − 2 S), r and S
/// the count and sum of the texels at or below v; with a + b = 2v + odd that is
/// (b − a) (2 G + odd r), G = r v − S = Σ (v − x) over those texels.
#[derive(Clone, Copy)]
struct SortedHalf {
    /// Per value v: G | r << 16 (G ≤ 16 · 255).
    gr: [u32; 256],
    sum: i32,
    sq: i32,
}

impl SortedHalf {
    fn new(s: &Block, h: usize) -> Self {
        let mut hist = [0u8; 256];
        let (mut sum, mut sq) = (0, 0);
        for t in s {
            let x = t[h];
            hist[usize::from(x)] += 1;
            sum += i32::from(x);
            sq += i32::from(x) * i32::from(x);
        }
        let mut gr = [0u32; 256];
        let (mut r, mut g) = (0u32, 0u32);
        for (x, e) in gr.iter_mut().enumerate() {
            // Every texel below x is one further from x than from x - 1.
            g += r;
            r += u32::from(hist[x]);
            *e = g | r << 16;
        }
        Self { gr, sum, sq }
    }

    /// Unweighted squared error of palette `p`, each texel at its nearest entry: what
    /// [`bc4::reindex_channel_err`] reports for its endpoints.
    #[inline]
    fn sse(&self, p: &Pal8) -> u64 {
        let top = i32::from(p.e0);
        let mut e = self.sq + 16 * top * top - 2 * top * self.sum;
        for m in 0..7 {
            let t = self.gr[usize::from(p.mid[m])];
            e -= i32::from(p.dq[m]) * (2 * (t & 0xffff) + (t >> 16) * u32::from(p.odd[m])) as i32;
        }
        e as u64
    }
}

/// BC7 far back-references, `back + 1..=far_back` blocks back: the whole-block copy and, for a
/// mode-6 prev, its endpoints re-indexed, the candidates that win there. Re-indexing the other
/// modes' heads too costs about 5% more CPU for no gain (Kodak-24 vs Oodle within 0.02%).
#[expect(
    clippy::too_many_arguments,
    reason = "the search state it updates is spread over the caller's locals"
)]
fn bc7_far(
    f7: &mut Far7,
    blocks: &[[u8; 16]],
    i: usize,
    back: usize,
    base: &[u8; 16],
    s: &Block,
    limit: u64,
    smooth: f64,
    min_bits: f64,
    fields: &mut FieldsSeen,
    seen: &mut Seen,
    model: &mut LzModel,
    best: &mut (f64, [u8; 16], f32, LzState),
    pool: Option<&mut Vec<([u8; 16], u64)>>,
    pen: &mut LumaPen<'_>,
) {
    let mut pool = pool;
    let (fin, fin_sums, far_back, w, lambda) = (f7.fin, f7.fin_sums, f7.far_back, f7.w, f7.lambda);
    let (n, base) = (16, *base);
    let src_sums = channel_sums(s);
    let far = far_back.min(i);
    if far <= back {
        return;
    }
    // The bound only tightens as `best` improves, so the filter's verdicts at the starting
    // bound hold for the whole scan. A dropped block's endpoints are not marked seen: a later
    // block with the same ones is dropped too, and anywhere else they would be rejected.
    // A candidate that cannot continue the previous match must beat the best on distortion plus
    // the fewest bits a block can cost; both kinds here start with the earlier block's first byte.
    let cont = model.continue_byte();
    let floor = |b0: u8| if cont == Some(b0) { 0.0 } else { min_bits };
    let q = f7.pre.query(
        s,
        w,
        &base,
        limit.min(((best.0 - if cont.is_some() { 0.0 } else { min_bits }).max(0.0) * 16.0 / smooth) as u64 + 2),
    );
    let lo = i - far;
    f7.pre.filter(lo, i - back, &q);
    for d in back + 1..=far {
        let j = i - d;
        let keep = f7.pre.mask[j - lo];
        if keep == 0 {
            continue;
        }
        let prev = blocks[j];
        let mut pair: [([u8; 16], u64, Option<&Block>); 2] = [([0u8; 16], UNKNOWN, None); 2];
        let mut np = 0;
        let bnd = limit.min(((best.0 - floor(prev[0])).max(0.0) * 16.0 / smooth) as u64 + 2);
        if keep & 1 != 0
            && let Some((_, prev_dec)) = &fin[j]
        {
            // The difference of the means bounds the error from below (Cauchy-Schwarz):
            // most copies from far back lose on it alone.
            let ps = &fin_sums[j];
            let lb: u64 = (0..4)
                .map(|c| u64::from(w[c]) * ((src_sums[c] - ps[c]).pow(2) as u64))
                .sum::<u64>()
                / 16;
            if lb <= bnd {
                pair[np] = (prev, block_sse(s, prev_dec, w), Some(prev_dec));
                np += 1;
            }
        }
        if keep & 2 != 0 && fields.endpoints.insert(field_key(&prev[..8])) {
            let mut c = base;
            c[..8].copy_from_slice(&prev[..8]);
            if let Some((c, e)) = bc7::reindex_bounded_with(&c, f7.pre.pal6[j].as_ref(), s, w, bnd, &mut fields.seg) {
                pair[np] = (c, e, None);
                np += 1;
            }
        }
        for &(c, err, pre) in &pair[..np] {
            if err > limit || same_bytes(&c, &base, 0, n) || !seen.insert(&c) {
                continue;
            }
            let dist = smooth * err as f64 / 16.0;
            if dist >= best.0 || (dist + min_bits >= best.0 && !model.may_continue(&c[..n])) {
                continue;
            }
            if let Some(pl) = pool.as_deref_mut() {
                pl.push((c, err));
            }
            let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(best.0, dist, lambda)) else {
                continue;
            };
            let mut jj = dist + lambda * bits as f64;
            if jj < best.0 {
                jj += pen(&c, dist, pre);
            }
            if jj < best.0 {
                *best = (jj, c, bits, rep);
            }
        }
    }
}

/// A scored candidate: (J, bytes, bits, parser state after it).
type Best = (f64, [u8; 16], f32, LzState);

/// The near-tie deferred decision's state (see `optimize_chunk`).
enum Phase {
    Free,
    /// Block i − 1 committed its best `a`; block i is being searched after it.
    EvalA {
        a: Best,
        b: Best,
        base: [u8; 16],
        bb: f32,
    },
    /// Block i − 1 committed its runner-up `b`; `ra` is block i's result after `a`.
    EvalB {
        a: Best,
        b: Best,
        base: [u8; 16],
        bb: f32,
        ra: (Best, Best, [u8; 16], f32),
    },
}

#[allow(
    unused_assignments,
    reason = "a commit that is taken back at once (the deferred pair's first choice, re-committed) leaves its undo record unread"
)]
fn optimize_chunk(
    format: Format,
    src: &[Block],
    blocks: &mut [[u8; 16]],
    alts: &[&[[u8; 16]]],
    w: &[u32; 4],
    p: &RdoParams,
    smooth_of: Option<&[f32]>,
) -> RdoStats {
    let n = format.block_bytes();
    let window = p.window_for(format);
    let refine_back = p.refine_back_for(format);
    let span_back = p.span_back_for(format);
    let channels = w.iter().filter(|&&x| x > 0).count().max(1) as f64;
    let mut model = LzModel::new(window, p.chain_depth);
    // Literal costs from the chunk's base encoding rather than learned as the chunk goes: the
    // start of a chunk then has realistic costs, and RDO's own copies do not skew them. Kodak-24
    // BD-rate: BC4 −1.3%, BC5 −0.4%, BC7 −0.1%. BC1 keeps learned costs: frozen ones are even in
    // `mipple check` but −19.8% → −19.2% vs bc7enc_rdo (worse at high λ).
    if format != Format::Bc1 {
        let sample: Vec<u8> = blocks.iter().flat_map(|b| b[..n].iter().copied()).collect();
        model.set_literals(&sample);
    }
    let mut stats = RdoStats {
        blocks: blocks.len(),
        ..Default::default()
    };
    let mut cands = Vec::with_capacity(64);
    // Up to ~50 candidates per back-reference (BC5).
    // BC4/BC5 far endpoints are re-indexed, so their bytes rarely match and the window does not
    // bound them; BC1's and BC7's stay within it.
    let far_back = match format {
        Format::Bc4 | Format::Bc5 => p.far_back_for(format),
        _ => p.far_back_for(format).min(window / n),
    };
    let max_back = p.max_back_for(format).min(window / n);
    let far_on = match format {
        Format::Bc1 => w[3] == 0,
        Format::Bc4 => w[1..] == [0, 0, 0],
        Format::Bc5 => w[2..] == [0, 0],
        Format::Bc3 | Format::Bc6h | Format::Bc6hSf16 | Format::Bc7 => false,
        Format::Etc2Rgb | Format::Etc2Rgba | Format::Etc2RgbA1 | Format::EacR11 | Format::EacRg11 => false,
        Format::EacR11Snorm | Format::EacRg11Snorm => false,
        crate::format::astc!() | Format::Uastc | Format::Etc1s => false,
    } && far_back > max_back;
    let mut far = FarEndpoints::new(format, if far_on { blocks.len() } else { 0 }, w);
    // Localized search (BC5's two channels): beyond the nearest `max_back` blocks, shape
    // signatures narrow the chunk's earlier blocks to `LOCAL_M`, the ranker to `local_k`, and
    // those (plus the blocks around the one above) get the full search. The ranker only chooses
    // where to look; every candidate is still scored exactly.
    let two = format == Format::Bc5 && w[0] > 0 && w[1] > 0;
    // BC4: the same with its own single-channel ranker ([`crate::ranker::bc4`]). BC7 has its own
    // ranker ([`crate::ranker::bc7`]), run after the far search.
    let one = format == Format::Bc4 && w[0] > 0;
    let bc7 = format == Format::Bc7;
    let local_k = if two || one || bc7 { p.local_k_for(format) } else { 0 };
    let dump = (two || one || bc7) && DUMP.lock().unwrap().is_some();
    let row_n = if local_k > 0 && p.row > 0 {
        2 * LOCAL_ROW_R + 1
    } else {
        0
    };
    let track = (two || one) && (local_k > 0 || dump);
    let track7 = bc7 && (local_k > 0 || dump);
    let mut sigs: Vec<[u8; 64]> = Vec::with_capacity(if track { blocks.len() } else { 0 });
    let mut rblocks: Vec<RankBlock> = Vec::with_capacity(if track && two && local_k > 0 { blocks.len() } else { 0 });
    let mut rblocks1: Vec<Rank1> = Vec::with_capacity(if track && one { blocks.len() } else { 0 });
    let mut rblocks7: Vec<RankBlock7> = Vec::with_capacity(if track7 { blocks.len() } else { 0 });
    let mut pre7: Vec<(u32, usize)> = Vec::new();
    let mut res7: Vec<(u32, usize)> = Vec::new();
    let mut decs: Vec<Block> = Vec::new();
    let mut scored: Vec<(f32, usize)> = Vec::new();
    let mut pick1 = crate::ranker::bc4::Scratch::default();
    let mut extra_ds: Vec<usize> = Vec::new();
    let mut gains: Vec<f32> = Vec::new();
    // A BC7 dump block searches the whole chunk.
    let all = if bc7 && dump { blocks.len() } else { 0 };
    // BC4/BC5 far candidates reach it only when they would enter the top K, a few per block (a
    // larger table slows every insert).
    let far_seen = match format {
        Format::Bc1 => far_back,
        _ => 8 * FAR_TOP_K,
    };
    let mut seen = Seen::new((max_back + local_k + row_n + all) * 50 + if far_on { far_seen } else { 0 });
    let mut seen_prev = Seen::new(max_back + local_k + row_n + all);
    // Only BC7's far search memoizes fields (BC4/BC5: a larger table slows every lookup).
    let fields_back = match format {
        Format::Bc4 | Format::Bc5 => max_back,
        _ => max_back.max(far_back),
    };
    let mut fields = FieldsSeen::new(fields_back + local_k + row_n + all);
    let mut dec = [[0u8; 4]; 16];
    let mut cdec = [[0u8; 4]; 16];
    let lambda = p.lambda as f64;
    // Luma term scale: γ·3 (luma's squared weights sum to about 1/3 of a channel's), per texel
    // (/16) and back from fixed point (/1e8).
    let luma = p.luma_weight_for(format) as f64 * 3.0 / 16.0 / 1e8;
    let original = p.verify_zstd_level.map(|_| blocks.to_vec());
    let mut fin: Vec<Option<(bc7::Bc7Block, Block)>> = Vec::with_capacity(blocks.len());
    // BC7: per-channel texel sums of each final block's decoding, for the far search's bound.
    let far7 = format == Format::Bc7 && far_back > max_back;
    let mut fin_sums: Vec<[i32; 4]> = Vec::new();
    let mut far7_pre = Far7Pre::new(w, if far7 { blocks.len() } else { 0 });

    // Near-tie deferred decision (an LZ optimal parse's "arrivals", two of them): when block i's
    // runner-up is within `defer_eps` of its best score, block i + 1 is searched after each and
    // the pair with the lower sum is kept. The search's pruning is relaxed by the same margin so
    // that runner-up is found (0: exact greedy search, byte-identical). Block i + 1's search after
    // the runner-up reuses the distortions of its search after the best: it reprices those
    // candidates and adds only the ones built from block i. Off in the training dump, which
    // cannot be taken back.
    let defer_eps = if dump { 0.0 } else { p.defer_for(format).max(0.0) as f64 };
    let track1 = 1.0 + defer_eps;
    let thr = |best: &Best, runner: &Best| best.0.max(runner.0.min(best.0 * track1));
    let no_runner: Best = (f64::INFINITY, [0; 16], 0.0, LzState::default());
    let mut phase = Phase::Free;
    let fast_b = defer_eps > 0.0;
    let mut pool: Vec<([u8; 16], u64)> = Vec::new();
    let mut far_top: Vec<(f64, [u8; 16], u64)> = Vec::with_capacity(FAR_TOP_K);
    let mut la_js: Vec<usize> = Vec::new();
    // The last committed block's undo record: model snapshot, its previous bytes, base bits, bits,
    // and whether it counted as changed.
    let mut saved: Option<(LzUndo, [u8; 16], f32, f32, bool)> = None;

    let mut i = 0;
    while i < blocks.len() {
        let s = &src[i];
        let smooth = match smooth_of {
            Some(m) => m[i],
            None => smooth_factor(s, w, p),
        } as f64;
        let score = |err: u64, bits: f32| smooth * err as f64 / 16.0 + lambda * bits as f64;
        // Luma error term (see `RdoParams::luma_weight`), added to a candidate's J only when it
        // could become the best or runner-up: it only ever adds, so every bound below stays valid.
        let lumw = luma * smooth;
        // `pre` is the candidate already decoded, when the caller has it (BC7's block error decodes).
        let pen = |c: &[u8; 16], dist: f64, pre: Option<&Block>, buf: &mut Block| -> f64 {
            if lumw <= 0.0 || dist <= 0.0 {
                return 0.0;
            }
            let d = match pre {
                Some(d) => d,
                None => {
                    format.decode_block(&c[..n], buf);
                    &*buf
                }
            };
            lumw * luma_sse(s, d) as f64
        };
        // Whether `block_err` leaves the candidate decoded in `dec`.
        let err_decodes = format == Format::Bc7;
        let mut base = blocks[i];
        format.decode_block(&base[..n], &mut dec);
        let mut base_err = block_sse(s, &dec, w);
        let mut base_pen = pen(&base, smooth * base_err as f64 / 16.0, Some(&dec), &mut cdec);
        let (mut base_bits, mut base_rep) = model.cost(&base[..n]);
        let mut runner = no_runner;
        let collecting = fast_b && matches!(phase, Phase::EvalA { .. });
        let fast = fast_b && matches!(phase, Phase::EvalB { .. });
        if collecting {
            pool.clear();
        }
        // Other base encodings (BC7: see `pipeline::encode`): the block starts from whichever
        // scores best.
        for a in alts.iter().map(|a| a[i]) {
            if same_bytes(&a, &base, 0, n) {
                continue;
            }
            format.decode_block(&a[..n], &mut dec);
            let a_err = block_sse(s, &dec, w);
            let (a_bits, a_rep) = model.cost(&a[..n]);
            let a_pen = pen(&a, smooth * a_err as f64 / 16.0, Some(&dec), &mut cdec);
            let ja = score(a_err, a_bits) + a_pen;
            let jb = score(base_err, base_bits) + base_pen;
            if ja < jb {
                runner = (jb, base, base_bits, base_rep);
                (base, base_err, base_bits, base_rep, base_pen) = (a, a_err, a_bits, a_rep, a_pen);
            } else if ja < runner.0 {
                runner = (ja, a, a_bits, a_rep);
            }
        }
        let base_unpacked = unpack_final(format, &base).map(|(u, _)| u);
        let base_half = base_half_err(format, &base, s, w);
        let min_bits = lambda * model.min_cost(n) as f64;
        // A candidate that cannot continue the previous match costs at least `min_bits`, so it must
        // beat the threshold by that much in distortion alone (the model is fixed within a block).
        let cont = model.continue_byte();
        let floor = |c: &[u8; 16]| if cont == Some(c[0]) { 0.0 } else { min_bits };
        // Error budget: a multiple of the base error, plus a floor so near-lossless blocks still
        // have room to move.
        let limit = p.error_limit(base_err, channels);
        let mut best = (score(base_err, base_bits) + base_pen, base, base_bits, base_rep);
        let j_start = best.0;

        let back = max_back.min(i);
        seen.clear();
        seen_prev.clear();
        fields.clear(s, w, format);
        extra_ds.clear();
        // BC4 (2048-block chunks): about one block in 2048, by a hash of its position and base
        // encoding, so every chunk position is sampled.
        let dump_blk = dump
            && i > back
            && if bc7 {
                dump7_pick(s)
            } else if one {
                (field_key(&base[..8]) ^ i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53 == 0
            } else {
                i % DUMP_EVERY == DUMP_EVERY - 1
            };
        if dump_blk {
            extra_ds.extend(back + 1..=i);
        } else if local_k > 0 && i > back && one && !fast {
            let rs = RankSrc1::new(s, base_err, lambda as f32, p.row);
            let picks = rs.pick(&rblocks1, i, back, LOCAL_M1, local_k, &mut pick1);
            extra_ds.extend(picks.iter().map(|&(_, d)| d));
            if p.row > 0 {
                for d in p.row.saturating_sub(LOCAL_ROW_R)..=p.row + LOCAL_ROW_R {
                    if d > back && d <= i && !extra_ds.contains(&d) {
                        extra_ds.push(d);
                    }
                }
            }
            extra_ds.sort_unstable();
        } else if local_k > 0 && i > back && !fast {
            let by = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0);
            let m = LOCAL_M.max(local_k);
            scored.clear();
            if bc7 {
                // The value SAD and the refit residual each narrow the nearest `LOCAL7_REACH`
                // blocks to `LOCAL7_M`; the ranker picks `local_k` of their union.
                let rs = RankSrc7::new(s, &base, base_err, smooth as f32, lambda as f32);
                rs.prefilter_top(
                    &rblocks7,
                    i,
                    back + 1..=i.min(p.local_reach.unwrap_or(LOCAL7_REACH)),
                    p.local_m.unwrap_or(LOCAL7_M),
                    &mut pre7,
                    &mut res7,
                );
                for l in [&pre7, &res7] {
                    scored.extend(l.iter().map(|&(_, d)| (0.0, d)));
                }
                scored.sort_unstable_by_key(|e| e.1);
                scored.dedup_by_key(|e| e.1);
                let wb = window / n;
                for e in &mut scored {
                    e.0 = -rs.mlp(&rs.features(&rblocks7[i - e.1], e.1, e.1 > wb));
                }
            } else {
                let sig = shape_sig(s, w);
                scored.extend((back + 1..=i).map(|d| (sad(&sigs[i - d], &sig, 0, 32) as f32, d)));
                if m < scored.len() {
                    scored.select_nth_unstable_by(m, by);
                    scored.truncate(m);
                }
                let rs = RankSrc::new(s, [0, 1], base_half, lambda as f32);
                for e in &mut scored {
                    e.0 = -rs.mlp(&rs.features(&rblocks[i - e.1], e.1));
                }
            }
            if local_k < scored.len() {
                scored.select_nth_unstable_by(local_k, by);
                scored.truncate(local_k);
            }
            extra_ds.extend(scored.iter().map(|&(_, d)| d));
            // The ranker rarely picks the blocks around the one above, yet in photos they win
            // often (Kodak-8 BD-rate −1.6% with radius 2 at max_back 128 and K = 16).
            if p.row > 0 {
                for d in p.row.saturating_sub(LOCAL_ROW_R)..=p.row + LOCAL_ROW_R {
                    if d > back && d <= i && !extra_ds.contains(&d) {
                        extra_ds.push(d);
                    }
                }
            }
            extra_ds.sort_unstable();
        }
        gains.clear();
        gains.resize(extra_ds.len(), 0.0);
        let mut near = best;
        let mut overall = best;
        let mut xi = usize::MAX;
        let mut far_done = false;
        for d in (1..=back).chain(extra_ds.iter().copied()) {
            if fast && d != 1 {
                far_done = true;
                continue;
            }
            // The training dump runs BC7's far search before the picks, to score them against the
            // near and far searches together; otherwise it runs after them (see below).
            if far7 && dump && !far_done && d > back {
                far_done = true;
                model.hint = 0;
                let mut f7 = Far7 {
                    fin: &fin,
                    fin_sums: &fin_sums,
                    pre: &mut far7_pre,
                    far_back,
                    w,
                    lambda,
                };
                bc7_far(
                    &mut f7,
                    blocks,
                    i,
                    back,
                    &base,
                    s,
                    limit,
                    smooth,
                    min_bits,
                    &mut fields,
                    &mut seen,
                    &mut model,
                    &mut best,
                    collecting.then_some(&mut pool),
                    &mut |c, d, pre| pen(c, d, pre, &mut cdec),
                );
            }
            model.hint = if d > back { d * n } else { 0 };
            if dump_blk && d > back {
                if xi == usize::MAX {
                    near = best;
                    overall = best;
                }
                xi = xi.wrapping_add(1);
                if best.0 < overall.0 {
                    overall = best;
                }
                best = near;
            }
            let prev = blocks[i - d];
            // Candidates depend only on (base, prev, source): a previous block identical to a
            // nearer one (flat or repeated areas) adds nothing new. Its nearer twin also gives
            // the shorter LZ offset, so skipping it never loses a better match.
            if !seen_prev.insert(&prev) {
                continue;
            }
            cands.clear();
            // Errors above this are rejected below anyway (over the limit, or distortion alone
            // no better than the best score, which only improves), so kernels may stop there.
            // The +2 covers rounding in the division.
            let bound = |best: f64| limit.min((best * 16.0 / smooth) as u64 + 2);
            candidates(
                format,
                &base,
                &prev,
                s,
                w,
                p.reduce_entropy,
                d <= span_back,
                d <= CROSS_BACK || d == p.row,
                &mut fields,
                bound(thr(&best, &runner)),
                pair(base_unpacked.as_ref(), fin[i - d].as_ref()),
                base_half,
                &mut cands,
            );
            for (c, known) in &cands {
                // Different previous blocks often yield the same candidate (e.g. a copied span
                // they share); within one block the model is unchanged, so a repeat scores the same.
                if same_bytes(c, &base, 0, n) || !seen.insert(c) {
                    continue;
                }
                let t = thr(&best, &runner);
                let fresh = err_decodes && *known == UNKNOWN;
                let err = match *known {
                    UNKNOWN => {
                        let b = bound((t - floor(c)).max(0.0));
                        block_err(format, &c[..n], s, w, b, (&base, base_half), &mut dec)
                    }
                    e => e,
                };
                if err > limit {
                    continue;
                }
                let dist = smooth * err as f64 / 16.0;
                if dist >= t {
                    continue;
                }
                // Even the cheapest possible coding would not beat the best.
                if dist + min_bits >= t && !model.may_continue(&c[..n]) {
                    continue;
                }
                if collecting {
                    pool.push((*c, err));
                }
                let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                    continue;
                };
                let mut j = dist + lambda * bits as f64;
                if j < runner.0 {
                    j += pen(c, dist, fresh.then_some(&dec), &mut cdec);
                }
                if j < best.0 {
                    runner = best;
                    best = (j, *c, bits, rep);
                } else if j < runner.0 {
                    runner = (j, *c, bits, rep);
                }
            }
            if dump_blk && d > back {
                gains[xi] = (near.0 - best.0) as f32;
            }
        }
        if dump_blk && xi != usize::MAX {
            if best.0 < overall.0 {
                overall = best;
            }
            best = overall;
            if bc7 {
                let rs = RankSrc7::new(s, &base, base_err, smooth as f32, lambda as f32);
                let g = DUMP_GROUP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Rows for the blocks within `DUMP7_M` of the best by either prefilter key (the
                // ranker sees those within `LOCAL7_M`), then one d = 0 row: the best gain of all,
                // and the block count.
                pre7.clear();
                res7.clear();
                for (k, &d) in extra_ds.iter().enumerate() {
                    let (v, r) = rs.prefilter(&rblocks7[i - d]);
                    pre7.push((v, k));
                    res7.push((r, k));
                }
                let mut rank = vec![u32::MAX; extra_ds.len()];
                for l in [&mut pre7, &mut res7] {
                    l.sort_unstable();
                    for (r, &(_, k)) in l.iter().enumerate() {
                        rank[k] = rank[k].min(r as u32);
                    }
                }
                let mut buf = Vec::with_capacity(4 * DUMP7_M * 92);
                for (k, &d) in extra_ds.iter().enumerate() {
                    if (rank[k] as usize) < DUMP7_M {
                        rs.dump_row(&mut buf, g, &rblocks7[i - d], d, d > window / n, gains[k], rank[k]);
                    }
                }
                buf.extend_from_slice(&g.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend(std::iter::repeat_n(0u8, 4 * crate::ranker::bc7::NIN));
                buf.extend_from_slice(&gains.iter().fold(0f32, |a, &b| a.max(b)).to_le_bytes());
                buf.extend_from_slice(&(extra_ds.len() as f32).to_le_bytes());
                use std::io::Write;
                DUMP.lock().unwrap().as_mut().unwrap().write_all(&buf).unwrap();
            } else if one {
                let rs = RankSrc1::new(s, base_err, lambda as f32, p.row);
                if let Some(wr) = DUMP.lock().unwrap().as_mut() {
                    let g = DUMP_GROUP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::ranker::bc4::dump_rows(wr, g, &rs, &rblocks1, i, &extra_ds, &gains, near.0);
                }
            } else {
                dump_rows(s, i, &extra_ds, &gains, near.0, &sigs, &decs, w, base_half, lambda);
            }
        }

        model.hint = 0;
        // Far endpoints: earlier blocks' endpoints beyond the main search, re-indexed. Each
        // distinct pair is tried at its nearest position only. BC1: only when a lower bound on its
        // error (the block mean's distance from the endpoints' segment) leaves it a chance. BC4/BC5:
        // the exact error of each pair comes cheap ([`SortedHalf`]), and only the `FAR_TOP_K`
        // lowest-error candidates are built and LZ-costed (and pooled for the deferred pass), and
        // only when the near search left J above `FAR4_GATE` of its start.
        if fast {
            for k in 0..pool.len() {
                let (c, err) = pool[k];
                if err > limit || same_bytes(&c, &base, 0, n) || !seen.insert(&c) {
                    continue;
                }
                let t = thr(&best, &runner);
                let dist = smooth * err as f64 / 16.0;
                if dist >= t || (dist + min_bits >= t && !model.may_continue(&c[..n])) {
                    continue;
                }
                let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                    continue;
                };
                let mut j = dist + lambda * bits as f64;
                if j < runner.0 {
                    j += pen(&c, dist, None, &mut cdec);
                }
                if j < best.0 {
                    runner = best;
                    best = (j, c, bits, rep);
                } else if j < runner.0 {
                    runner = (j, c, bits, rep);
                }
            }
        }
        if far_on && i > back && !fast && format != Format::Bc1 && best.0 >= FAR4_GATE * j_start {
            far_top.clear();
            // The FAR_TOP_K-th lowest distortion so far.
            let mut kth = f64::INFINITY;
            let half0 = SortedHalf::new(s, 0);
            let halves = [half0, if far.fields == 2 { SortedHalf::new(s, 1) } else { half0 }];
            // Fixed over the scan: best and runner change only below.
            let t = thr(&best, &runner);
            for d in back + 1..=far_back.min(i) {
                let j = i - d;
                for h in 0..far.fields {
                    if !far.latest[j * far.fields + h] {
                        continue;
                    }
                    // A BC5 candidate keeps base's other half.
                    let err = u64::from(w[h]) * halves[h].sse(&far.pal[j * far.fields + h])
                        + if far.fields == 2 { base_half[1 - h] } else { 0 };
                    let dist = smooth * err as f64 / 16.0;
                    if err > limit || dist >= t.min(kth) {
                        continue;
                    }
                    let c = far.candidate(&base, &blocks[j], h, s, w);
                    if same_bytes(&c, &base, 0, n)
                        || !seen.insert(&c)
                        || (dist + min_bits >= t && !model.may_continue(&c[..n]))
                    {
                        continue;
                    }
                    if far_top.len() < FAR_TOP_K {
                        far_top.push((dist, c, err));
                    } else {
                        let worst = (0..far_top.len()).max_by(|&a, &b| far_top[a].0.total_cmp(&far_top[b].0));
                        far_top[worst.unwrap()] = (dist, c, err);
                    }
                    if far_top.len() == FAR_TOP_K {
                        kth = far_top.iter().map(|e| e.0).fold(f64::NEG_INFINITY, f64::max);
                    }
                }
            }
            far_top.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for &(dist, c, err) in &far_top {
                let t = thr(&best, &runner);
                if dist >= t || (dist + min_bits >= t && !model.may_continue(&c[..n])) {
                    continue;
                }
                if collecting {
                    pool.push((c, err));
                }
                let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                    continue;
                };
                let jj = dist + lambda * bits as f64;
                if jj < best.0 {
                    runner = best;
                    best = (jj, c, bits, rep);
                } else if jj < runner.0 {
                    runner = (jj, c, bits, rep);
                }
            }
        } else if far_on && i > back && !fast && format == Format::Bc1 {
            let (m, slack) = far.mean(s);
            for d in back + 1..=far_back.min(i) {
                let j = i - d;
                for h in 0..far.fields {
                    let Some(lb) = far.lower_bound(j, h, &m, slack) else {
                        continue;
                    };
                    let t = thr(&best, &runner);
                    if smooth * lb >= t || (16.0 * lb) as u64 > limit {
                        continue;
                    }
                    let c = far.candidate(&base, &blocks[j], h, s, w);
                    if same_bytes(&c, &base, 0, n) || !seen.insert(&c) {
                        continue;
                    }
                    let bnd = limit.min(((t - floor(&c)).max(0.0) * 16.0 / smooth) as u64 + 2);
                    let err = block_err(format, &c[..n], s, w, bnd, (&base, base_half), &mut dec);
                    if err > limit {
                        continue;
                    }
                    let dist = smooth * err as f64 / 16.0;
                    if dist >= t || (dist + min_bits >= t && !model.may_continue(&c[..n])) {
                        continue;
                    }
                    if collecting {
                        pool.push((c, err));
                    }
                    let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                        continue;
                    };
                    let mut jj = dist + lambda * bits as f64;
                    if jj < runner.0 {
                        jj += pen(&c, dist, err_decodes.then_some(&dec), &mut cdec);
                    }
                    if jj < best.0 {
                        runner = best;
                        best = (jj, c, bits, rep);
                    } else if jj < runner.0 {
                        runner = (jj, c, bits, rep);
                    }
                }
            }
        }

        // BC7's far search, after the picks: it is skipped when they already cut J below
        // `FAR7_GATE` of its start (Kodak 1-6: −13% RDO time for +0.24% BD-rate; moving it after
        // the picks alone changes nothing, −0.02%).
        if far7 && !far_done && i > back && !fast && (dump || best.0 >= FAR7_GATE * j_start) {
            let mut f7 = Far7 {
                fin: &fin,
                fin_sums: &fin_sums,
                pre: &mut far7_pre,
                far_back,
                w,
                lambda,
            };
            bc7_far(
                &mut f7,
                blocks,
                i,
                back,
                &base,
                s,
                limit,
                smooth,
                min_bits,
                &mut fields,
                &mut seen,
                &mut model,
                &mut best,
                collecting.then_some(&mut pool),
                &mut |c, d, pre| pen(c, d, pre, &mut cdec),
            );
        }

        // Lookahead (BC1): the endpoints of upcoming blocks' base encodings (the next
        // `LOOKAHEAD`, and the `2 * LOOKAHEAD_ROW + 1` around the block below), re-indexed. A
        // block that adopts one leaves that block a cheap copy when its turn comes.
        if format == Format::Bc1 && !fast {
            la_js.clear();
            la_js.extend(i + 1..(i + 1 + LOOKAHEAD).min(blocks.len()));
            if p.row > 0 {
                let c = i + p.row;
                la_js.extend(
                    (c.saturating_sub(LOOKAHEAD_ROW)..=c + LOOKAHEAD_ROW)
                        .filter(|&j| j > i + LOOKAHEAD && j < blocks.len()),
                );
            }
            for &j in &la_js {
                let (r, rgb_err) = bc1::reindex_err(&blocks[j][..8], s, w);
                let mut c = [0u8; 16];
                c[..8].copy_from_slice(&r);
                if same_bytes(&c, &base, 0, n) || !seen.insert(&c) {
                    continue;
                }
                let t = thr(&best, &runner);
                let err = if w[3] == 0 {
                    rgb_err
                } else {
                    let bnd = limit.min(((t - floor(&c)).max(0.0) * 16.0 / smooth) as u64 + 2);
                    block_err(format, &c[..n], s, w, bnd, (&base, base_half), &mut dec)
                };
                if err > limit {
                    continue;
                }
                let dist = smooth * err as f64 / 16.0;
                if dist >= t || (dist + min_bits >= t && !model.may_continue(&c[..n])) {
                    continue;
                }
                if collecting {
                    pool.push((c, err));
                }
                let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                    continue;
                };
                let mut jj = dist + lambda * bits as f64;
                if jj < runner.0 {
                    jj += pen(&c, dist, None, &mut cdec);
                }
                if jj < best.0 {
                    runner = best;
                    best = (jj, c, bits, rep);
                } else if jj < runner.0 {
                    runner = (jj, c, bits, rep);
                }
            }
        }

        // Refinement: the search copies whole blocks, whole fields with the other refit, and
        // nearby spans; mixing one field of an earlier block into the chosen one can still win.
        if refine_back > 0 && !same_bytes(&best.1, &base, 0, n) && !fast {
            let flds: &[(usize, usize)] = match format {
                Format::Bc1 => &[(0, 4), (4, 8)],
                Format::Bc3 => &[(0, 2), (2, 8), (8, 12), (12, 16)],
                Format::Bc4 => &[(0, 2), (2, 8)],
                Format::Bc5 => &[(0, 2), (2, 8), (8, 10), (10, 16)],
                // Mode 6 (most RDO output): mode, endpoints and P0; then P1 and the indices.
                Format::Bc7 => &[(0, 8), (8, 16)],
                Format::Bc6h | Format::Bc6hSf16 => &[(0, 16)],
                Format::Etc2Rgb | Format::Etc2RgbA1 => &[(0, 4), (4, 8)],
                Format::Etc2Rgba => &[(0, 2), (2, 8), (8, 12), (12, 16)],
                Format::EacR11 | Format::EacR11Snorm => &[(0, 2), (2, 8)],
                Format::EacRg11 | Format::EacRg11Snorm => &[(0, 2), (2, 8), (8, 10), (10, 16)],
                crate::format::astc!() | Format::Uastc | Format::Etc1s => &[(0, 16)],
            };
            let cur = best.1;
            // Each candidate changes one field, so for BC5 it keeps one half of `cur`.
            let cur_half = base_half_err(format, &cur, s, w);
            // BC7 reaches past the exhaustive depth (32) to the whole window.
            let depth = if bc7 {
                refine_back.min(i).min(window / n)
            } else {
                back.min(refine_back)
            };
            // Mode 6 halves are scored without a decode (most BC7 RDO output is mode 6). A mode-6
            // block skips other modes' first halves: those hybrids (another mode's bit layout over
            // its indices) never won on Kodak-24 or Poly Haven, and their full decode cost about 3%.
            let m6 = (bc7 && bc7::is_mode6(&cur)).then(|| (bc7::Mode6Lo::new(&cur, s, w), bc7::Mode6Hi::new(&cur, s)));
            let half = |c: &[u8; 16], k: usize| u64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap());
            for &(a, b) in flds {
                for d in 1..=depth {
                    let prev = &blocks[i - d];
                    if same_bytes(prev, &cur, a, b) || (m6.is_some() && a == 0 && !bc7::is_mode6(prev)) {
                        continue;
                    }
                    let mut c = cur;
                    c[a..b].copy_from_slice(&prev[a..b]);
                    if same_bytes(&c, &base, 0, n) || !seen.insert(&c) {
                        continue;
                    }
                    let t = thr(&best, &runner);
                    let bnd = limit.min(((t - floor(&c)).max(0.0) * 16.0 / smooth) as u64 + 2);
                    let mut fresh = false;
                    let err = match &m6 {
                        Some((lo, _)) if a == 8 => lo.err(half(&c, 1), bnd),
                        Some((_, hi)) if bc7::is_mode6(prev) => hi.err(half(&c, 0), s, w, bnd),
                        _ => {
                            fresh = err_decodes;
                            block_err(format, &c[..n], s, w, bnd, (&cur, cur_half), &mut dec)
                        }
                    };
                    if err > limit {
                        continue;
                    }
                    let dist = smooth * err as f64 / 16.0;
                    if dist >= t || (dist + min_bits >= t && !model.may_continue(&c[..n])) {
                        continue;
                    }
                    if collecting {
                        pool.push((c, err));
                    }
                    let Some((bits, rep)) = model.cost_until(&c[..n], bit_budget(t, dist, lambda)) else {
                        continue;
                    };
                    let mut j = dist + lambda * bits as f64;
                    if j < runner.0 {
                        j += pen(&c, dist, fresh.then_some(&dec), &mut cdec);
                    }
                    if j < best.0 {
                        runner = best;
                        best = (j, c, bits, rep);
                    } else if j < runner.0 {
                        runner = (j, c, bits, rep);
                    }
                }
            }
        }
        // Commit `$best` as block `$k` (`$base`: its base encoding, `$bb`: the base's bits).
        macro_rules! commit {
            ($k:expr, $best:expr, $base:expr, $bb:expr) => {{
                let k: usize = $k;
                let best: Best = $best;
                let base: [u8; 16] = $base;
                let bb: f32 = $bb;
                let changed = !same_bytes(&best.1, &base, 0, n);
                saved = Some((model.snapshot(), blocks[k], bb, best.2, changed));
                stats.est_bits_before += bb as f64;
                stats.est_bits_after += best.2 as f64;
                stats.changed += usize::from(changed);
                blocks[k] = best.1;
                if track {
                    format.decode_block(&best.1[..n], &mut dec);
                    if !one {
                        sigs.push(shape_sig(&dec, w));
                    }
                    if dump && !one {
                        decs.push(dec);
                    }
                    if one {
                        rblocks1.push(Rank1::new(&dec, &best.1[..8]));
                    } else if local_k > 0 {
                        rblocks.push(RankBlock::new(&dec, [0, 1]));
                    }
                }
                if track7 {
                    format.decode_block(&best.1[..n], &mut dec);
                    rblocks7.push(RankBlock7::new(&dec, &best.1));
                }
                fin.push(unpack_final(format, &best.1));
                if far7 {
                    fin_sums.push(fin[k].as_ref().map_or([0; 4], |(_, d)| channel_sums(d)));
                    far7_pre.push(&best.1, fin[k].as_ref().map(|(_, d)| channel_sums(d)));
                }
                model.push(&best.1[..n], best.3);
                if far_on {
                    far.push(k, &best.1);
                }
            }};
        }
        // Take back the commit of block `$k` (the last one).
        macro_rules! undo {
            ($k:expr) => {{
                let k: usize = $k;
                debug_assert!(!dump);
                let (mu, orig, bb, bits, changed) = saved.take().unwrap();
                model.undo(&mu);
                stats.est_bits_before -= bb as f64;
                stats.est_bits_after -= bits as f64;
                stats.changed -= usize::from(changed);
                if track7 {
                    rblocks7.pop();
                }
                if far7 {
                    fin_sums.pop();
                    far7_pre.pop(&blocks[k]);
                }
                blocks[k] = orig;
                if track {
                    if !one {
                        sigs.pop();
                    }
                    if one {
                        rblocks1.pop();
                    } else if local_k > 0 {
                        rblocks.pop();
                    }
                }
                fin.pop();
                if far_on {
                    far.pop();
                }
            }};
        }
        // Commit the block's result, deferring the decision when its runner-up nearly ties.
        macro_rules! decide {
            ($res:expr) => {{
                let (bst, run, bs, bbits): (Best, Best, [u8; 16], f32) = $res;
                let tie = defer_eps > 0.0
                    && i + 1 < blocks.len()
                    && run.0.is_finite()
                    && run.1[..n] != bst.1[..n]
                    && run.0 <= bst.0 * (1.0 + defer_eps);
                commit!(i, bst, bs, bbits);
                if tie {
                    phase = Phase::EvalA {
                        a: bst,
                        b: run,
                        base: bs,
                        bb: bbits,
                    };
                }
            }};
        }
        {
            let res = (best, runner, base, base_bits);
            match std::mem::replace(&mut phase, Phase::Free) {
                Phase::Free => decide!(res),
                Phase::EvalA { a, b, base: pb, bb } => {
                    // Block i scored after the best for i − 1: now after its runner-up.
                    undo!(i - 1);
                    commit!(i - 1, b, pb, bb);
                    phase = Phase::EvalB {
                        a,
                        b,
                        base: pb,
                        bb,
                        ra: res,
                    };
                    continue;
                }
                Phase::EvalB { a, b, base: pb, bb, ra } => {
                    let chosen = if b.0 + res.0.0 < a.0 + ra.0.0 {
                        res
                    } else {
                        undo!(i - 1);
                        commit!(i - 1, a, pb, bb);
                        ra
                    };
                    decide!(chosen);
                }
            }
        }
        i += 1;
    }

    // Safety net: the rate model is an estimate. If real Zstd says RDO did not help this
    // chunk, keep the base encoding (better quality at the same or smaller size).
    let sure = format == Format::Bc7 && stats.est_bits_after <= VERIFY_SKIP7 * stats.est_bits_before;
    if let (Some(level), Some(original), false) = (p.verify_zstd_level, original, sure) {
        let size = |bs: &[[u8; 16]], level: i32| {
            let flat: Vec<u8> = bs.iter().flat_map(|b| b[..n].iter().copied()).collect();
            zstd_size(&flat, level)
        };
        // A fast first look: a chunk clearly smaller at Zstd level 1 is smaller at any level.
        let quick = level > 1 && size(blocks, 1) as f64 <= VERIFY_QUICK * size(&original, 1) as f64;
        if !quick && size(blocks, level) >= size(&original, level) {
            blocks.copy_from_slice(&original);
            stats.changed = 0;
            stats.est_bits_after = stats.est_bits_before;
            stats.reverted_chunks = 1;
        }
    }
    stats
}

/// BC7 chunks whose estimated size after RDO is at most this fraction of the base's skip the Zstd
/// check. On Kodak-24 no chunk ever failed it (λ 0.1 to 40), and among chunks estimated at 0.6 or
/// less the real ratio was at most 0.69 (BC7's model is close: the real ratio exceeded the
/// estimate by at most 0.22, at λ 0.1). The check is two Zstd-19 compressions per chunk, about 5%
/// of BC7 RDO's CPU time at λ 1; this skips 43% of chunks at λ 1 and all from about λ 10. BC1,
/// BC4 and BC5 keep it: their estimates miss by up to 0.7, and a few chunks do fail.
const VERIFY_SKIP7: f64 = 0.6;

/// The size of `data` compressed by Zstd at `level` (`usize::MAX` on failure), as
/// `zstd::bulk::compress` would make it, with a context kept per thread: a fresh one per call
/// allocates and clears its tables each time, which cost the RDO checks more page faults than
/// compressing took.
pub(crate) fn zstd_size(data: &[u8], level: i32) -> usize {
    thread_local! {
        static ZSTD: std::cell::RefCell<Option<(zstd::bulk::Compressor<'static>, Vec<u8>)>> =
            const { std::cell::RefCell::new(None) };
    }
    ZSTD.with_borrow_mut(|z| {
        if z.is_none() {
            *z = zstd::bulk::Compressor::new(level).ok().map(|c| (c, Vec::new()));
        }
        let Some((c, buf)) = z else { return usize::MAX };
        if c.set_compression_level(level).is_err() {
            return usize::MAX;
        }
        buf.clear();
        buf.reserve(zstd::compress_bound(data.len()));
        c.compress_to_buffer(data, buf).unwrap_or(usize::MAX)
    })
}
/// Chunks at most this fraction of the base's size under Zstd level 1 skip the check at the
/// requested level. On Kodak-24 (λ 0.25 to 3) the level-19 ratio exceeded the level-1 ratio by at
/// most 0.065, so such a chunk is still at most 0.97 of the base's size. A level-19 compression costs
/// about 100 level-1 compressions; this skips most of the check's 3% of BC7 RDO CPU at λ 1.
pub(crate) const VERIFY_QUICK: f64 = 0.9;

/// BC7 far search: skipped when the near search and the picks already cut J to this fraction
/// of its start.
const FAR7_GATE: f64 = 0.8;

/// BC4/BC5 far endpoints: skipped when the near search already cut J to this fraction of its
/// start (Kodak-24 BD-rate, λ 0.5-8: BC4 −0.204% against −0.219% ungated, BC5 −0.555% against
/// −0.556%, for 1.13× / 1.08× the time against 1.19× / 1.16× ungated, λ 2, ±5%; 0.8: BC4 −0.203%,
/// BC5 −0.533%; 0.9: −0.185% / −0.418%).
const FAR4_GATE: f64 = 0.7;

/// BC4/BC5 far endpoints: how many of the lowest-error candidates are LZ-costed. Most far wins
/// are a better endpoint pair, not cheaper bytes: BC4 Kodak-24 BD-rate (λ 0.5-8, 1024 blocks deep)
/// −0.18% / −0.22% / −0.23% at 4 / 8 / 16.
const FAR_TOP_K: usize = 8;

/// BC1 lookahead: upcoming blocks whose base endpoints are tried (6 Kodak images: BD-rate −0.42%
/// with the blocks around the one below, within noise of the time).
const LOOKAHEAD: usize = 16;
/// BC1 lookahead: blocks either side of the one directly below whose base endpoints are tried.
const LOOKAHEAD_ROW: usize = 4;

/// Localized search: blocks the shape signatures pass to the ranker.
const LOCAL_M: usize = 128;
/// Localized BC4 search: blocks the shape and value SADs pass to the ranker (half each).
const LOCAL_M1: usize = 128;
/// Localized search: blocks either side of the one directly above that are also searched.
const LOCAL_ROW_R: usize = 2;
/// Ranker training dumps: one block in this many searches every far block of its chunk.
const DUMP_EVERY: usize = 512;

/// BC7 localized search: blocks each prefilter key passes to the ranker. On Kodak-24 against Oodle, 16
/// matched 8 within 0.07% at every λ for about 2% more CPU time (and 32 cost 6% more again); 4 lost about 0.07%.
const LOCAL7_M: usize = 8;
/// Localized BC7 search: how far back the prefilter looks. An eighth of a 64 KiB chunk: against 2048 (cloud A/B
/// and Oodle table, Kodak-24), 1.17× / 1.21× less time at λ 1 / 10 for 0.1-0.4 points of each λ 10-40 lead over
/// Oodle; 1024 was 1.07× faster for 0.1-0.2, and 256 no faster than 512 for more loss.
const LOCAL7_REACH: usize = 512;
/// BC7 ranker training dumps: blocks dumped per prefilter key (see `optimize_chunk`).
const DUMP7_M: usize = 64;

/// BC7 ranker training dumps: about one block in 256, chosen by a hash of its texels (fixed
/// positions would sample the same columns of every chunk).
fn dump7_pick(s: &Block) -> bool {
    let h = s.iter().fold(0x811c_9dc5u32, |h, t| {
        (h ^ u32::from_le_bytes(*t)).wrapping_mul(0x0100_0193)
    });
    h.wrapping_mul(0x9e37_79b1) >> 24 == 0
}

/// Ranker training rows (`MIPPLE_LOCAL_DUMP=path`; BC4, BC5 and BC7), appended by every encode in
/// the process: a development hook for `scripts/train_ranker*.py`, not used otherwise. Every
/// `DUMP_EVERY`-th block searches every far block of its chunk, each scored on its own against
/// the near search's best, and writes one row per far block.
pub static DUMP: std::sync::LazyLock<std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>>> =
    std::sync::LazyLock::new(|| {
        std::sync::Mutex::new(
            std::env::var_os("MIPPLE_LOCAL_DUMP").map(|p| {
                std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap())
            }),
        )
    });
static DUMP_GROUP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// One row per far block j = i − d (two weighted channels): u32 group, u16 × 18 features
/// [d, shape SAD ×2, decoded-vs-source SAD ×2, |sum diff| ×2, |range diff| ×2, source range ×2,
/// refit residual ×2 (least squares of the source on j's shape), copy SSE / 4 ×2,
/// base half SSE / 4 ×2, 100·λ],
/// f32 gain (near best J − best J with j's candidates, ≥ 0), f32 near best J.
#[expect(
    clippy::too_many_arguments,
    reason = "diagnostic dump of everything the search saw for one block"
)]
fn dump_rows(
    s: &Block,
    i: usize,
    ds: &[usize],
    gains: &[f32],
    near_j: f64,
    sigs: &[[u8; 64]],
    decs: &[Block],
    w: &[u32; 4],
    base_half: [u64; 2],
    lambda: f64,
) {
    use std::io::Write;
    let chs: Vec<usize> = (0..4).filter(|&c| w[c] > 0).collect();
    let sig = shape_sig(s, w);
    let stat = |b: &Block, c: usize| {
        let (mut lo, mut hi, mut sum) = (255u32, 0u32, 0u32);
        for t in b {
            let v = t[c] as u32;
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v;
        }
        (hi - lo, sum)
    };
    let g = DUMP_GROUP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut buf = Vec::with_capacity(ds.len() * 48);
    for (k, &d) in ds.iter().enumerate() {
        let (o, p) = (&sigs[i - d], &decs[i - d]);
        let mut f = [0u16; 18];
        f[0] = d as u16;
        for (slot, &c) in chs.iter().enumerate() {
            f[1 + slot] = sad(o, &sig, slot * 16, 16) as u16;
            f[3 + slot] = (0..16).map(|t| s[t][c].abs_diff(p[t][c]) as u16).sum();
            let ((rs, ss), (rp, sp)) = (stat(s, c), stat(p, c));
            f[5 + slot] = ss.abs_diff(sp) as u16;
            f[7 + slot] = rs.abs_diff(rp) as u16;
            f[9 + slot] = rs as u16;
            let q = &o[slot * 16..slot * 16 + 16];
            let (mut s1, mut s2, mut q1, mut q2, mut sq) = (0f64, 0f64, 0f64, 0f64, 0f64);
            let mut cp = 0u32;
            for t in 0..16 {
                let (x, y) = (s[t][c] as f64, q[t] as f64);
                s1 += x;
                s2 += x * x;
                q1 += y;
                q2 += y * y;
                sq += x * y;
                cp += (s[t][c] as i32 - p[t][c] as i32).pow(2) as u32;
            }
            let vs = s2 - s1 * s1 / 16.0;
            let vq = q2 - q1 * q1 / 16.0;
            let cov = sq - s1 * q1 / 16.0;
            let res = if vq > 0.0 { vs - cov * cov / vq } else { vs };
            f[11 + slot] = res.clamp(0.0, 65535.0) as u16;
            f[13 + slot] = (cp / 4).min(65535) as u16;
            f[15 + slot] = (base_half[slot] / 4).min(65535) as u16;
        }
        f[17] = (lambda * 100.0).min(65535.0) as u16;
        buf.extend_from_slice(&g.to_le_bytes());
        for x in f {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        buf.extend_from_slice(&gains[k].to_le_bytes());
        buf.extend_from_slice(&(near_j as f32).to_le_bytes());
    }
    if let Some(wr) = DUMP.lock().unwrap().as_mut() {
        wr.write_all(&buf).unwrap();
        wr.flush().unwrap();
    }
}

/// Runs RDO over one mip level's blocks in place. `src` holds the source texels per block.
pub fn optimize(format: Format, src: &[Block], blocks: &mut [[u8; 16]], w: &[u32; 4], p: &RdoParams) -> RdoStats {
    optimize_with_alt(format, src, blocks, &[], w, p)
}

/// [`optimize`] with other base encodings per block (each of `alts` is as long as `blocks`): each
/// block starts from whichever scores best.
///
/// # Panics
///
/// For ASTC, whose blocks are not the 4x4 source blocks this pass scores against
/// ([`crate::astc::encode::rdo::optimize`] is its pass), and ETC1S, whose encoder trades error for
/// size itself ([`crate::etc1s::encode`]).
pub fn optimize_with_alt(
    format: Format,
    src: &[Block],
    blocks: &mut [[u8; 16]],
    alts: &[Vec<[u8; 16]>],
    w: &[u32; 4],
    p: &RdoParams,
) -> RdoStats {
    assert!(
        !format.is_astc() && format != Format::Etc1s,
        "RDO works on 4x4 blocks; {format} has its own pass"
    );
    assert_eq!(src.len(), blocks.len());
    if !p.enabled() || blocks.is_empty() {
        return RdoStats {
            blocks: blocks.len(),
            ..Default::default()
        };
    }
    crate::sched::run(vec![chunk_tasks(format, src, blocks, alts, *w, *p)])[0]
}

/// [`optimize_with_alt`]'s chunks as independent tasks, for [`crate::sched::run`] to run beside
/// other levels' chunks. RDO must be enabled.
pub(crate) fn chunk_tasks<'a>(
    format: Format,
    src: &'a [Block],
    blocks: &'a mut [[u8; 16]],
    alts: &'a [Vec<[u8; 16]>],
    w: [u32; 4],
    p: RdoParams,
) -> Vec<crate::sched::Task<'a>> {
    assert!(
        !format.is_astc() && format != Format::Etc1s,
        "RDO works on 4x4 blocks; {format} has its own pass"
    );
    assert_eq!(src.len(), blocks.len());
    let chunk = (p.chunk_bytes_for(format) / format.block_bytes()).max(1);
    let mut smooth = smooth_map(src, &w, &p);
    // Which channels hold X and Y.
    let xy = match format {
        Format::Bc5 | Format::EacRg11 | Format::EacRg11Snorm => Some((0, 1)),
        Format::Uastc => Some((0, 3)),
        _ => None,
    };
    if let Some((x, y)) = xy
        && p.normal_map
        && p.normal_weight > 0.0
    {
        let base = smooth.unwrap_or_else(|| src.iter().map(|b| smooth_factor(b, &w, &p)).collect());
        smooth = Some(
            base.iter()
                .zip(src)
                .map(|(&f, b)| f * normal_factor(b, x, y, p.normal_weight))
                .collect(),
        );
    }
    src.chunks(chunk)
        .zip(blocks.chunks_mut(chunk))
        .enumerate()
        .map(|(k, (s, b))| {
            let range = k * chunk..k * chunk + s.len();
            let a: Vec<&[[u8; 16]]> = alts.iter().map(|a| &a[range.clone()]).collect();
            let q: Option<Vec<f32>> = smooth.as_ref().map(|m| m[range].to_vec());
            crate::sched::Task::new(s.len(), move || {
                if format == Format::Uastc {
                    crate::uastc::rdo::optimize_chunk(s, b, &p, q.as_deref())
                } else {
                    optimize_chunk(format, s, b, &a, &w, &p, q.as_deref())
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat normals keep the plain weight; tilted ones, whose reconstructed Z amplifies X/Y error,
    /// weigh more, with Z² floored so near-horizontal normals stay finite.
    #[test]
    fn normal_factor_grows_with_tilt() {
        let block = |r: u8, g: u8| [[r, g, 255, 255]; 16];
        let flat = normal_factor(&block(128, 128), 0, 1, 1.0);
        assert!((flat - 1.0).abs() < 1e-3, "{flat}");
        let tilted = normal_factor(&block(200, 128), 0, 1, 1.0);
        assert!(tilted > 1.1, "{tilted}");
        let edge = normal_factor(&block(255, 255), 0, 1, 1.0);
        assert!(edge.is_finite() && edge > tilted && edge <= 1.0 + 2.0 / (2.0 * NORMAL_Z2_MIN));
        assert_eq!(normal_factor(&block(200, 128), 0, 1, 0.0), 1.0);
    }

    /// The kept context gives what a fresh one does, across levels and sizes in any order.
    #[test]
    fn zstd_size_matches_a_fresh_context() {
        let mut seed = 7u32;
        let data: Vec<u8> = (0..40_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if i % 3 == 0 { (seed >> 24) as u8 } else { (i / 7) as u8 }
            })
            .collect();
        for &(len, level) in &[(16384, 19), (16384, 1), (40_000, 19), (100, 3), (16384, 19), (0, 1)] {
            let d = &data[..len];
            assert_eq!(
                zstd_size(d, level),
                zstd::bulk::compress(d, level).unwrap().len(),
                "{len} {level}"
            );
        }
    }

    /// A model taken back from the thread's cache prices blocks as a new one does, whatever the
    /// last user left in it.
    #[test]
    fn cached_lz_model_matches_a_new_one() {
        let mut seed = 3u32;
        let blocks: Vec<[u8; 16]> = (0..600)
            .map(|i| {
                std::array::from_fn(|k| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if k < 8 { (i / 5 + k) as u8 } else { (seed >> 28) as u8 }
                })
            })
            .collect();
        let mut dirty = LzModel::take_cached(4096, 8);
        dirty.set_literals(&blocks[0]);
        dirty.hint = 48;
        for b in &blocks[..300] {
            let (_, st) = dirty.cost(b);
            dirty.push(b, st);
        }
        dirty.give_back();
        for frozen in [false, true] {
            let mut a = LzModel::take_cached(16384, 16);
            let mut b = LzModel::new(16384, 16);
            if frozen {
                a.set_literals(blocks.as_flattened());
                b.set_literals(blocks.as_flattened());
            }
            for blk in &blocks {
                let (ca, sa) = a.cost(blk);
                assert_eq!((ca.to_bits(), sa), (b.cost(blk).0.to_bits(), b.cost(blk).1));
                a.push(blk, sa);
                b.push(blk, sa);
            }
            a.give_back();
        }
    }

    /// Throwaway profile of one RDO chunk (BC7, λ = 1, entropy-reduced base) over a Kodak image:
    /// time and counts per stage of the candidate loop. Mirrors `optimize_chunk` with timers.
    #[test]
    #[ignore = "timing report; run by hand with --nocapture on a quiet machine"]
    fn profile_rdo_stages() {
        use std::time::{Duration, Instant};
        let path = std::env::var("MIPPLE_PROFILE_IMG").unwrap_or("test-images/kodak/kodim01.png".into());
        let img = image::open(path).unwrap().to_rgba8();
        let mut surf = crate::surface::Surface::new(img.width(), img.height());
        for (x, y, p) in img.enumerate_pixels() {
            surf.set(x, y, p.0);
        }
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let format = match env("MIPPLE_PROFILE_FMT", "bc7").as_str() {
            "bc1" => Format::Bc1,
            "bc3" => Format::Bc3,
            "bc4" => Format::Bc4,
            "bc5" => Format::Bc5,
            "bc6h" => Format::Bc6h,
            _ => Format::Bc7,
        };
        let opts = crate::format::BlockOpts {
            effort: crate::format::DEFAULT_EFFORT,
            reduce_entropy: true,
            srgb: false,
            luma_alpha: false,
        };
        let (src, mut blocks) = crate::pipeline::encode_base(&surf, format, opts);
        let (src, blocks) = (&src[..4096], &mut blocks[..4096]);
        let w = format.error_weights();
        let p = RdoParams {
            reduce_entropy: true,
            max_back: Some(env("MIPPLE_PROFILE_BACK", "32").parse().unwrap()),
            span_back: Some(env("MIPPLE_PROFILE_SPAN_BACK", "100000").parse().unwrap()),
            window: Some(env("MIPPLE_PROFILE_WINDOW", "2048").parse().unwrap()),
            ..RdoParams::with_lambda(env("MIPPLE_PROFILE_LAMBDA", "1").parse().unwrap())
        };
        let lambda = p.lambda as f64;
        let n = format.block_bytes();
        let mut model = LzModel::new(p.window_for(format), p.chain_depth);
        let (mut t_gen, mut t_dec, mut t_cost) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let (mut n_gen, mut n_dec, mut n_cost, mut n_dup) = (0usize, 0usize, 0usize, 0usize);
        let mut n_lb = 0usize;
        let (mut n_limit, mut n_dist) = (0usize, 0usize);
        let back = p.max_back_for(format).min(p.window_for(format) / n);
        let mut wins = std::collections::BTreeMap::new();
        let mut seen = Seen::new(back * 50);
        let mut seen_prev = Seen::new(back);
        let mut fields = FieldsSeen::new(back);
        let mut cands = Vec::new();
        let mut dec = [[0u8; 4]; 16];
        let mut fin: Vec<Option<(bc7::Bc7Block, Block)>> = Vec::with_capacity(blocks.len());
        let t_all = Instant::now();
        for i in 0..blocks.len() {
            let base = blocks[i];
            let s = &src[i];
            let base_unpacked = unpack_final(format, &base).map(|(u, _)| u);
            format.decode_block(&base[..n], &mut dec);
            let base_err = block_sse(s, &dec, &w);
            let smooth = smooth_factor(s, &w, &p) as f64;
            let channels = w.iter().filter(|&&x| x > 0).count().max(1) as f64;
            let limit = p.error_limit(base_err, channels);
            let (base_bits, base_rep) = model.cost(&base[..n]);
            let mut best = (
                smooth * base_err as f64 / 16.0 + lambda * base_bits as f64,
                base,
                base_bits,
                base_rep,
            );
            let base_half = base_half_err(format, &base, s, &w);
            let min_bits = lambda * model.min_cost(n) as f64;
            seen.clear();
            seen_prev.clear();
            fields.clear(s, &w, format);
            let mut win = None;
            for d in 1..=back.min(i) {
                let prev = blocks[i - d];
                if !seen_prev.insert(&prev) {
                    continue;
                }
                let t0 = Instant::now();
                cands.clear();
                candidates(
                    format,
                    &base,
                    &prev,
                    s,
                    &w,
                    p.reduce_entropy,
                    d <= p.span_back_for(format),
                    false,
                    &mut fields,
                    limit.min((best.0 * 16.0 / smooth) as u64 + 2),
                    pair(base_unpacked.as_ref(), fin[i - d].as_ref()),
                    base_half,
                    &mut cands,
                );
                t_gen += t0.elapsed();
                n_gen += cands.len();
                for (ci, (c, known)) in cands.iter().enumerate() {
                    if same_bytes(c, &base, 0, n) || !seen.insert(c) {
                        n_dup += 1;
                        continue;
                    }
                    let t1 = Instant::now();
                    let bound = limit.min((best.0 * 16.0 / smooth) as u64 + 2);
                    let err = match *known {
                        UNKNOWN => block_err(format, &c[..n], s, &w, bound, (&base, base_half), &mut dec),
                        e => e,
                    };
                    t_dec += t1.elapsed();
                    n_dec += 1;
                    if err > limit {
                        n_limit += 1;
                        continue;
                    }
                    let dist = smooth * err as f64 / 16.0;
                    if dist >= best.0 {
                        n_dist += 1;
                        continue;
                    }
                    if dist + min_bits >= best.0 && !model.may_continue(&c[..n]) {
                        n_lb += 1;
                        continue;
                    }
                    let t2 = Instant::now();
                    let r = model.cost_until(&c[..n], bit_budget(best.0, dist, lambda));
                    t_cost += t2.elapsed();
                    n_cost += 1;
                    let Some((bits, rep)) = r else { continue };
                    let j = dist + lambda * bits as f64;
                    if j < best.0 {
                        best = (j, *c, bits, rep);
                        win = Some((d, ci));
                    }
                }
            }
            if let Some((d, ci)) = win {
                let bucket = match d {
                    1..=8 => 0,
                    9..=32 => 1,
                    33..=128 => 2,
                    _ => 3,
                };
                *wins.entry((bucket, ci.min(63))).or_insert(0usize) += 1;
            }
            blocks[i] = best.1;
            fin.push(unpack_final(format, &best.1));
            model.push(&best.1[..n], best.3);
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!("blocks {}  total {:.1} ms", blocks.len(), ms(t_all.elapsed()));
        println!("generate  {:8.1} ms  {n_gen} candidates", ms(t_gen));
        println!("decode+sse{:8.1} ms  {n_dec} decoded ({n_dup} duplicates)", ms(t_dec));
        println!("          over limit {n_limit}, distortion alone worse {n_dist}, rate bound {n_lb}");
        println!("lz cost   {:8.1} ms  {n_cost} costed", ms(t_cost));
        // Winning candidates by distance bucket (1-8, 9-32, 33-128, 129+) and candidate index.
        for b in 0..4 {
            let row: Vec<String> = wins
                .iter()
                .filter(|((bb, _), _)| *bb == b)
                .map(|((_, ci), v)| format!("{ci}:{v}"))
                .collect();
            println!("wins d-bucket {b}: {}", row.join(" "));
        }
    }

    /// [`Far7Pre`] only drops what the exact tests reject: a mode-6 re-indexing whose error is
    /// within the bound, or a whole-block copy whose mean bound is, is always kept. Other modes'
    /// heads are never re-indexed.
    #[test]
    fn far7_prefilter_keeps_what_the_exact_tests_keep() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut dec = [[0u8; 4]; 16];
        let (mut dropped, mut tested) = (0, 0);
        for w in [[1u32, 1, 1, 1], [1, 1, 1, 0], [2, 3, 1, 5]] {
            for k in 0..6000 {
                let base_c: [u8; 4] = std::array::from_fn(|_| next() as u8);
                let step: [i32; 4] = std::array::from_fn(|_| (next() % 9) as i32 - 4);
                let noise = [0i32, 2, 8, 40][k % 4];
                let px: Block = std::array::from_fn(|i| {
                    std::array::from_fn(|c| {
                        let n = if noise > 0 {
                            (next() % (2 * noise as u64 + 1)) as i32 - noise
                        } else {
                            0
                        };
                        (i32::from(base_c[c]) + step[c] * i as i32 + n).clamp(0, 255) as u8
                    })
                });
                let mut prev: [u8; 16] = std::array::from_fn(|_| next() as u8);
                // Mode 6 or a multi-subset mode (the rest of the first byte random).
                let mode = [6u8, 0, 1, 2, 3, 7][k % 6];
                prev[0] = (prev[0] & !(((2u16 << mode) - 1) as u8)) | 1 << mode;
                let base: [u8; 16] = std::array::from_fn(|_| next() as u8);
                let mut pre = Far7Pre::new(&w, 1);
                Format::Bc7.decode_block(&prev, &mut dec);
                let ps = channel_sums(&dec);
                pre.push(&prev, Some(ps));
                // Whole-block copy: the exact test keeps it iff floor(S / 16) <= bound.
                let src = channel_sums(&px);
                let lb: u64 = (0..4)
                    .map(|c| u64::from(w[c]) * ((src[c] - ps[c]).pow(2) as u64))
                    .sum::<u64>()
                    / 16;
                let q = pre.query(&px, &w, &base, lb);
                pre.filter(0, 1, &q);
                assert_ne!(pre.mask[0] & 1, 0, "whole copy at its own bound {lb}");
                if mode != 6 {
                    let q = pre.query(&px, &w, &base, u64::MAX / 32);
                    pre.filter(0, 1, &q);
                    assert_eq!(pre.mask[0] & 2, 0, "mode {mode} re-indexed");
                    continue;
                }
                // Re-indexing: kept at its own error and above.
                let mut c = base;
                c[..8].copy_from_slice(&prev[..8]);
                let mut seg = bc7::SegBound::new(&px, &w);
                let Some((_, exact)) = bc7::reindex_bounded(&c, &px, &w, u64::MAX, &mut seg) else {
                    continue;
                };
                for bound in [exact, exact + 1] {
                    let q = pre.query(&px, &w, &base, bound);
                    pre.filter(0, 1, &q);
                    assert_ne!(pre.mask[0] & 2, 0, "re-index at bound {bound}, error {exact}, w {w:?}");
                }
                let q = pre.query(&px, &w, &base, exact / 2);
                pre.filter(0, 1, &q);
                tested += 1;
                dropped += usize::from(pre.mask[0] & 2 == 0);
            }
        }
        // It must also drop something.
        println!("dropped {dropped} of {tested} at half the error");
        assert!(dropped * 4 > tested, "dropped {dropped} of {tested}");
    }

    /// [`Far7Pre::filter`] over a sliding range of blocks with many repeated heads: the
    /// whole-copy bit of every block, and the re-index bit exactly for the mode-6 blocks that pass
    /// the segment test and whose head no later block of the range has (a full scan's verdicts,
    /// with the twins the endpoints memo would skip dropped).
    #[test]
    fn far7_live_heads_match_a_full_scan() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let w = [2u32, 3, 1, 5];
        let heads: Vec<[u8; 8]> = (0..12)
            .map(|k| {
                let mut h: [u8; 8] = std::array::from_fn(|_| next() as u8);
                let mode = if k < 9 { 6 } else { [0u8, 1, 7][k % 3] };
                h[0] = (h[0] & !(((2u16 << mode) - 1) as u8)) | 1 << mode;
                h
            })
            .collect();
        let (back, far) = (3, 40);
        let mut pre = Far7Pre::new(&w, 2000);
        let mut raws: Vec<[u8; 16]> = Vec::new();
        let (mut ones, mut twos) = (0, 0);
        for i in 1..2000usize {
            let mut raw: [u8; 16] = std::array::from_fn(|_| next() as u8);
            raw[..8].copy_from_slice(&heads[(next() % 12) as usize]);
            let sums: [i32; 4] = std::array::from_fn(|_| 1740 + (next() % 600) as i32);
            pre.push(&raw, (next() % 8 != 0).then_some(sums));
            raws.push(raw);
            let (lo, hi) = (i.saturating_sub(far), i.saturating_sub(back));
            if hi <= lo {
                continue;
            }
            let px: Block = std::array::from_fn(|_| std::array::from_fn(|_| next() as u8));
            let base: [u8; 16] = std::array::from_fn(|_| next() as u8);
            let q = pre.query(&px, &w, &base, next() % 60_000);
            pre.filter(lo, hi, &q);
            for j in lo..hi {
                let mut lb = 0f32;
                let (mut len2, mut dot) = (0f32, 0f32);
                let mut ab = [0f32; 4];
                let mut am = [0f32; 4];
                for c in 0..4 {
                    let d = q.sums[c] - pre.sums[c][j];
                    lb += q.w[c] * d * d;
                    ab[c] = pre.b[c][j] + q.p1[c] - pre.a[c][j];
                    am[c] = q.mean[c] - pre.a[c][j];
                    len2 += ab[c] * ab[c];
                    dot += am[c] * ab[c];
                }
                let t = (dot / len2.max(1e-30)).clamp(0.0, 1.0);
                let d2: f32 = (0..4).map(|c| (am[c] - t * ab[c]).powi(2)).sum();
                let latest = !(j + 1..hi).any(|k| raws[k][..8] == raws[j][..8]);
                let want = u8::from(lb <= q.lb_thr) | u8::from(d2 <= q.thr6 && latest) << 1;
                assert_eq!(pre.mask[j - lo], want, "block {j} of {lo}..{hi}");
                ones += usize::from(want & 1);
                twos += usize::from(want >> 1);
            }
        }
        assert!(ones > 1000 && twos > 1000, "copies {ones} re-indexes {twos}");
    }

    /// The sorted-run error of a BC4 endpoint pair is what re-indexing it reports.
    #[test]
    fn sorted_half_matches_reindex() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..2000 {
            let mut src = [[0u8; 4]; 16];
            // Narrow and full-range blocks.
            let (lo, span) = (next() as u8, (next() % 256) as u16 + 1);
            for t in &mut src {
                t[1] = (u16::from(lo) + (next() % u64::from(span)) as u16).min(255) as u8;
            }
            let half = SortedHalf::new(&src, 1);
            for _ in 0..8 {
                let (a, b) = (next() as u8, next() as u8);
                if a <= b {
                    continue;
                }
                let (_, want) = bc4::reindex_channel_err(&[a, b, 0, 0, 0, 0, 0, 0], &bc4::channel(&src, 1));
                assert_eq!(half.sse(&Pal8::new(a, b)), want, "{a} {b} {src:?}");
            }
        }
    }

    #[test]
    fn fused_error_kernels_match_decode() {
        // xorshift: deterministic random blocks and sources.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut dec = [[0u8; 4]; 16];
        // ETC2 / EAC twice: with their own weights, and with every channel weighted.
        const ETC: [Format; 7] = [
            Format::Etc2Rgb,
            Format::Etc2Rgba,
            Format::Etc2RgbA1,
            Format::EacR11,
            Format::EacRg11,
            Format::EacR11Snorm,
            Format::EacRg11Snorm,
        ];
        let formats = [Format::Bc1, Format::Bc4, Format::Bc5]
            .into_iter()
            .chain(ETC)
            .chain(ETC);
        for (k, format) in formats.enumerate() {
            let w = if k < 3 + ETC.len() {
                format.error_weights()
            } else {
                [3, 5, 2, 7]
            };
            for _ in 0..2000 {
                let mut raw = [0u8; 16];
                for b in &mut raw {
                    *b = next() as u8;
                }
                let mut src = [[0u8; 4]; 16];
                src.iter_mut().flatten().for_each(|b| *b = next() as u8);
                let n = format.block_bytes();
                format.decode_block(&raw[..n], &mut dec);
                let exact = block_sse(&src, &dec, &w);
                let mut scratch = [[0u8; 4]; 16];
                // A base block sharing one half (or neither) with the candidate.
                let mut base = [0u8; 16];
                for b in &mut base {
                    *b = next() as u8;
                }
                let keep = next() % 3;
                if keep < 2 {
                    let r = keep as usize * 8..keep as usize * 8 + 8;
                    base[r.clone()].copy_from_slice(&raw[r]);
                }
                let base = (&base, base_half_err(format, &base, &src, &w));
                assert_eq!(
                    block_err(format, &raw[..n], &src, &w, u64::MAX, base, &mut scratch),
                    exact
                );
                // A bound below the error may stop early but must still report more than it.
                let bound = next() % (exact + 1);
                let e = block_err(format, &raw[..n], &src, &w, bound, base, &mut scratch);
                assert!(if exact > bound { e > bound } else { e == exact });
            }
        }
    }

    #[test]
    fn repeated_data_is_cheap() {
        let mut m = LzModel::new(1024, 16);
        let block = [7u8, 1, 200, 33, 90, 14, 15, 16];
        let (fresh, s0) = m.cost(&block);
        m.push(&block, s0);
        let (again, s1) = m.cost(&block);
        assert!(again < fresh / 3.0, "fresh {fresh} again {again}");
        assert_eq!(s1.reps[0], 8);
        assert!(s1.tail_match);
        // Once a run is established, extending it is nearly free.
        m.push(&block, s1);
        let (extend, _) = m.cost(&block);
        assert!(extend <= 1.0, "extend {extend}");
    }

    #[test]
    fn repeats_inside_a_candidate_are_cheap() {
        let m = LzModel::new(1024, 16);
        let half = [7u8, 1, 200, 33, 90, 14, 15, 16];
        let mut twice = [0u8; 16];
        twice[..8].copy_from_slice(&half);
        twice[8..].copy_from_slice(&half);
        let mut distinct = twice;
        distinct[8..].copy_from_slice(&[99, 98, 97, 96, 95, 94, 93, 92]);
        let (a, _) = m.cost(&twice);
        let (b, _) = m.cost(&distinct);
        assert!(a < b * 0.75, "repeated {a} vs distinct {b}");
    }

    /// The default ASTC λ hits the tuned knots and grows with the footprint.
    #[test]
    fn astc_default_lambda_knots() {
        let l = |f| RdoParams::astc_default_lambda(f, 5);
        let l0 = |f| RdoParams::astc_default_lambda(f, 0);
        for (f, want, want0) in [
            (Format::Astc4x4, 0.03, 0.03),
            (Format::Astc5x5, 0.03 + 0.27 * 9.0 / 20.0, 0.03 + 0.27 * 9.0 / 20.0),
            (Format::Astc6x5, 0.03 + 0.27 * 14.0 / 20.0, 0.26),
            (Format::Astc6x6, 0.3, 0.3),
            (Format::Astc8x5, 0.3 + 0.2 * 4.0 / 28.0, 0.85),
            (Format::Astc8x6, 0.3 + 0.2 * 12.0 / 28.0, 1.5),
            (Format::Astc10x5, 0.3 + 0.2 * 14.0 / 28.0, 2.0),
            (Format::Astc10x6, 0.3 + 0.2 * 24.0 / 28.0, 3.0),
            (Format::Astc8x8, 0.5, 3.0),
            (Format::Astc10x8, 2.0, 3.0),
            (Format::Astc10x10, 3.5, 3.5),
            (Format::Astc12x10, 4.5, 4.5),
            (Format::Astc12x12, 6.0, 6.0),
        ] {
            assert!((l(f) - want).abs() < 1e-6, "{f}: {}", l(f));
            assert!((l0(f) - want0).abs() < 1e-6, "{f} effort 0: {}", l0(f));
        }
        let mut astc: Vec<Format> = Format::ALL.iter().copied().filter(|f| f.is_astc()).collect();
        astc.sort_by_key(|f| {
            let (w, h) = f.block_dims();
            w * h
        });
        assert!(astc.windows(2).all(|w| l(w[0]) <= l(w[1]) && l0(w[0]) <= l0(w[1])));
        assert!(astc.iter().all(|&f| l0(f) >= l(f)));
        assert_eq!(l(Format::Bc7), 0.0);
        assert_eq!(l0(Format::Bc7), 0.0);
    }
}
