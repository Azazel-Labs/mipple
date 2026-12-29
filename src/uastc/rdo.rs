//! UASTC's rate-distortion pass.
//!
//! Like [`crate::rdo`]'s, a greedy walk that scores each block's choices by error plus λ times the
//! bits the LZ model expects, against the blocks already written. A block can keep its base
//! encoding, copy an earlier block whole, or share part of one: a UASTC block is a head (mode,
//! hints, partition, endpoints) followed by its weights, so either
//!
//! * an earlier head with weights picked for this block ([`reweight`]), or
//! * an earlier block's weights with endpoints refitted to this block ([`refit`]).
//!
//! Errors are those of the ASTC decode. The ETC hints sit in the head, so a shared head brings
//! another block's hints with it: they are kept where they do nearly as well as this block's own
//! ([`Hints::error`]), and replaced otherwise.

use super::Uastc;
use super::encode::{refit, reweight, weights};
use super::hints::Hints;
use super::tables::SOLID;
use crate::rdo::{BlockSet, LzModel, LzState, RdoParams, RdoStats, bit_budget};
use crate::surface::{Block, Rgba, block_sse};

/// Earlier blocks tried for their heads and weights unless `--refine-back` says.
pub(crate) const REFINE_BACK: usize = 64;
/// Borrowed hints may leave this many times the ETC error of the block's own, ...
const HINT_RATIO: f32 = 1.5;
/// ... plus this much squared error (an RMS of 3 over 16 texels of 3 channels).
const HINT_FLOOR: f32 = 432.0;
/// Hints picked during the search ([`Hints::choose`]'s effort).
const HINT_EFFORT: u8 = 3;

/// An earlier block's fields, for sharing them.
struct Prev {
    bytes: [u8; 16],
    u: Option<(Uastc, [[Rgba; 2]; 3])>,
}

impl Prev {
    fn new(bytes: [u8; 16]) -> Self {
        let u = Uastc::unpack(&bytes)
            .filter(|u| u.mode != SOLID)
            .map(|u| (u, u.endpoints()));
        Prev { bytes, u }
    }
}

/// A block's best choice so far.
#[derive(Clone, Copy)]
struct Pick {
    score: f64,
    bytes: [u8; 16],
    bits: f32,
    state: LzState,
}

/// `u` with the hints to store: `theirs` where they do nearly as well on this block as its own.
fn settle(u: &mut Uastc, theirs: Hints, px: &Block) {
    let mut dec: Block = [[0; 4]; 16];
    u.decode_reference(&mut dec);
    let own = Hints::choose(u, &dec, px, HINT_EFFORT);
    let (etc, eac) = own.error(u, &dec, px);
    let (etc2, eac2) = theirs.error(u, &dec, px);
    let near = |a: u32, b: u32| b as f32 <= a as f32 * HINT_RATIO + HINT_FLOOR;
    u.hints = if near(etc, etc2) { theirs } else { own };
    u.hints.etc2 = if near(eac, eac2) { theirs.etc2 } else { own.etc2 };
}

/// Runs the pass over one chunk's blocks in place. `src` holds the source texels per block and
/// `smooth` each block's distortion weight ([`crate::rdo::smooth_map`]).
pub(crate) fn optimize_chunk(
    src: &[Block],
    blocks: &mut [[u8; 16]],
    p: &RdoParams,
    smooth: Option<&[f32]>,
) -> RdoStats {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx2(src: &[Block], blocks: &mut [[u8; 16]], p: &RdoParams, smooth: Option<&[f32]>) -> RdoStats {
        walk(src, blocks, p, smooth)
    }
    match crate::simd::level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` returns Avx2 only when the CPU reports AVX2 and FMA.
        crate::simd::Level::Avx2 => unsafe { avx2(src, blocks, p, smooth) },
        _ => walk(src, blocks, p, smooth),
    }
}

#[inline(always)]
fn walk(src: &[Block], blocks: &mut [[u8; 16]], p: &RdoParams, smooth: Option<&[f32]>) -> RdoStats {
    let format = crate::format::Format::Uastc;
    let xy = p.normal_map;
    let w = weights(xy);
    // A normal map's X and Y count once each, as in the formats that store nothing else.
    let share = if xy { 1.0 / 3.0 } else { 1.0 };
    let count = blocks.len();
    let window = p.window_for(format);
    let max_back = p.max_back_for(format).min(window / 16);
    let refine_back = p.refine_back_for(format).min(window / 16);
    let mut model = LzModel::take_cached(window, p.chain_depth);
    model.set_literals(blocks.as_flattened());
    let lambda = p.lambda as f64;
    let ratio2 = (p.max_rms_ratio as f64).powi(2);
    let original = p.verify_zstd_level.map(|_| blocks.to_vec());
    let mut stats = RdoStats {
        blocks: count,
        ..Default::default()
    };
    let mut prevs: Vec<Prev> = Vec::with_capacity(count);
    // The chosen blocks' decodes and their channel sums.
    let mut decs: Vec<Block> = Vec::with_capacity(count);
    let mut sums: Vec<[i32; 4]> = Vec::with_capacity(count);
    let sum = |b: &Block| -> [i32; 4] { std::array::from_fn(|c| b.iter().map(|t| t[c] as i32).sum()) };
    let (mut seen, mut heads, mut tails) = (BlockSet::default(), BlockSet::default(), BlockSet::default());
    for i in 0..count {
        let px = &src[i];
        let base = blocks[i];
        let mut dec: Block = [[0; 4]; 16];
        super::decode(&base, &mut dec);
        let base_err = block_sse(px, &dec, &w);
        let factor = smooth.map_or_else(|| crate::rdo::smooth_factor(px, &w, p), |s| s[i]) as f64 * share;
        let dims = if xy {
            6.0
        } else if px.iter().any(|t| t[3] != 255) {
            4.0
        } else {
            3.0
        };
        let limit = (base_err as f64 * ratio2 + 16.0 * dims * (p.min_rms as f64).powi(2)) as u64;
        let (base_bits, base_state) = model.cost(&base);
        let min_bits = lambda * model.min_cost(16) as f64;
        let mut best = Pick {
            score: factor * base_err as f64 / 16.0 + lambda * base_bits as f64,
            bytes: base,
            bits: base_bits,
            state: base_state,
        };
        // `bytes`' score if it beats `best`.
        let price = |bytes: [u8; 16], err: u64, best: &Pick| -> Option<Pick> {
            let dist = factor * err as f64 / 16.0;
            if err > limit || dist >= best.score || (dist + min_bits >= best.score && !model.may_continue(&bytes)) {
                return None;
            }
            let (bits, state) = model.cost_until(&bytes, bit_budget(best.score, dist, lambda))?;
            let score = dist + lambda * bits as f64;
            (score < best.score).then_some(Pick {
                score,
                bytes,
                bits,
                state,
            })
        };
        seen.clear();
        seen.insert(u128::from_le_bytes(base));
        let mine = sum(px);
        for j in (i.saturating_sub(max_back)..i).rev() {
            if !seen.insert(u128::from_le_bytes(prevs[j].bytes)) {
                continue;
            }
            // Each channel's error is at least its summed difference squared over the texels.
            let least = (0..4)
                .map(|c| (mine[c] - sums[j][c]).pow(2) as u64 * w[c] as u64)
                .sum::<u64>()
                / 16;
            if least > limit || factor * least as f64 / 16.0 >= best.score {
                continue;
            }
            if let Some(b) = price(prevs[j].bytes, block_sse(px, &decs[j], &w), &best) {
                best = b;
            }
        }
        heads.clear();
        tails.clear();
        for j in (i.saturating_sub(refine_back)..i).rev() {
            let Some((u, ends)) = &prevs[j].u else { continue };
            let v = u128::from_le_bytes(prevs[j].bytes);
            let start = Uastc::weight_start(u.mode);
            let tail = (v >> start) << start | (u.mode as u128) << 7 | (u.pattern as u128) << 2 | (u.ccs & 3) as u128;
            let mut cands = [None, None];
            if heads.insert(v & ((1u128 << start) - 1)) {
                cands[0] = reweight(u, ends, px, xy);
            }
            if tails.insert(tail) {
                cands[1] = refit(u, px, xy);
            }
            for (mut c, err) in cands.into_iter().flatten() {
                // With the earlier block's hints first: their bytes are the cheapest it can have.
                c.hints = u.hints;
                if price(c.pack(), err as u64, &best).is_none() {
                    continue;
                }
                settle(&mut c, u.hints, px);
                let bytes = c.pack();
                debug_assert_eq!(err as u64, {
                    let mut d: Block = [[0; 4]; 16];
                    super::decode(&bytes, &mut d);
                    block_sse(px, &d, &w)
                });
                if let Some(b) = price(bytes, err as u64, &best) {
                    best = b;
                }
            }
        }
        stats.est_bits_before += base_bits as f64;
        stats.est_bits_after += best.bits as f64;
        if best.bytes != base {
            stats.changed += 1;
            super::decode(&best.bytes, &mut dec);
            blocks[i] = best.bytes;
        }
        sums.push(sum(&dec));
        decs.push(dec);
        prevs.push(Prev::new(best.bytes));
        model.push(&best.bytes, best.state);
    }
    model.give_back();
    // The rate model is an estimate: keep the base encoding if real Zstd says this did not help.
    if let (Some(level), Some(original), true) = (p.verify_zstd_level, original, stats.changed > 0) {
        let size = |b: &[[u8; 16]]| crate::rdo::zstd_size(b.as_flattened(), level);
        if size(blocks) >= size(&original) {
            blocks.copy_from_slice(&original);
            stats.changed = 0;
            stats.est_bits_after = stats.est_bits_before;
            stats.reverted_chunks = 1;
        }
    }
    stats
}
