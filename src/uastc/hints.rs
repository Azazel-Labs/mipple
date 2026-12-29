//! The transcoding hints of UASTC blocks: how a transcoder should make ETC1, ETC2 EAC and BC1
//! from a block.
//!
//! None of them changes what a block decodes to as ASTC or BC7. The specification defines the
//! fields but not all of what a transcoder does with them, so [`etc1_block`] and [`eac_block`]
//! model the published transcoder's behavior: it averages each ETC1 subblock's texels, quantizes
//! and biases the averages, and picks selectors by luma. The hints here are the ones that leave
//! that process with the least error against the source.
//!
//! The BC1 hints stay clear. Set, they let a transcoder skip its BC1 encode by reusing the block's
//! endpoints and weights, which is faster and worse.

use super::Uastc;
use super::tables::SOLID;
use crate::eac::TABLES;
use crate::etc::MODIFIERS;
use crate::surface::{Block, Rgba};

/// The ETC1 bias that leaves an average alone (but for 0 and the maximum, which it moves by one).
const NEUTRAL: u8 = 13;
/// The EAC table of flat alpha: its fifth modifier is 0.
const FLAT_TABLE: u8 = 13;

/// A block's transcoding hints. Fields a mode does not store are left at their defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hints {
    /// Whether BC1 can reuse the block's endpoints.
    pub bc1: [bool; 2],
    pub etc1_flip: bool,
    /// Differential rather than individual colors.
    pub etc1_diff: bool,
    pub etc1_inten: [u8; 2],
    /// How the subblocks' quantized averages move ([`biased`]).
    pub etc1_bias: u8,
    /// EAC table (low nibble) and multiplier (high nibble).
    pub etc2: u8,
    /// Solid blocks: every texel's modifier, from the most negative (0) to the most positive (3).
    pub solid_sel: u8,
    /// Solid blocks: the ETC1 base color, in 5 bits (differential) or 4.
    pub solid_rgb: [u8; 3],
}

/// The four modifiers of an ETC1 table, ascending.
#[inline(always)]
fn modifiers(inten: usize) -> [i32; 4] {
    let [a, b] = MODIFIERS[inten];
    [-b, -a, a, b]
}

/// Widens an ETC1 color channel of 5 bits (`diff`) or 4 to 8.
#[inline(always)]
fn widen(v: i32, diff: bool) -> i32 {
    if diff { v << 3 | v >> 2 } else { v * 17 }
}

/// Whether raster texel `i` is in the second ETC1 subblock.
#[inline(always)]
fn second(i: usize, flip: bool) -> bool {
    if flip { i >= 8 } else { i & 2 != 0 }
}

/// The specification's `apply_etc1_bias`: what a bias hint makes of a subblock's quantized
/// average, in a color space of `0..=limit`.
fn biased(color: [i32; 3], bias: u8, limit: i32, sub: usize) -> [i32; 3] {
    // Biases that move one channel of one subblock: (bias, subblock, channel, step).
    const SINGLE: [(u8, usize, usize, i32); 12] = [
        (2, 0, 0, -1),
        (5, 0, 1, -1),
        (6, 0, 2, -1),
        (7, 0, 0, 1),
        (11, 0, 1, 1),
        (15, 0, 2, 1),
        (18, 1, 0, -1),
        (19, 1, 1, -1),
        (20, 1, 2, -1),
        (21, 1, 0, 1),
        (24, 1, 1, 1),
        (8, 1, 2, 1),
    ];
    // Biases that move whole subblocks: (bias, first's step, second's).
    const BOTH: [(u8, [i32; 2]); 6] = [
        (10, [-2, -2]),
        (27, [-1, 0]),
        (28, [1, -1]),
        (29, [0, 1]),
        (30, [0, -1]),
        (31, [1, 0]),
    ];
    let delta: [i32; 3] = if let Some(&(_, s, c, d)) = SINGLE.iter().find(|x| x.0 == bias) {
        std::array::from_fn(|k| if s == sub && c == k { d } else { 0 })
    } else if let Some(&(_, d)) = BOTH.iter().find(|x| x.0 == bias) {
        [d[sub]; 3]
    } else {
        // One base-3 digit per channel.
        [1, 3, 9].map(|div| (bias as i32 / div) % 3 - 1)
    };
    std::array::from_fn(|c| {
        let (v, d) = (color[c], delta[c]);
        if v == 0 {
            if d == -2 { 3 } else { d + 1 }
        } else if v == limit {
            v + d - 1
        } else if (0..=limit).contains(&(v + d)) {
            v + d
        } else {
            v - d
        }
    })
}

/// [`biased`] tabulated: for each bias and subblock, the three channels' steps.
fn steps() -> &'static [[[i8; 3]; 2]; 32] {
    static T: std::sync::OnceLock<[[[i8; 3]; 2]; 32]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        // Mid-range values move by exactly the step.
        std::array::from_fn(|b| std::array::from_fn(|s| biased([8; 3], b as u8, 31, s).map(|v| (v - 8) as i8)))
    })
}

/// [`biased`] for channel values, from its step.
#[inline(always)]
fn step(v: i32, d: i32, limit: i32) -> i32 {
    if v == 0 {
        if d == -2 { 3 } else { d + 1 }
    } else if v == limit {
        v + d - 1
    } else if v + d < 0 || v + d > limit {
        v - d
    } else {
        v + d
    }
}

/// One way of splitting a block's texels into ETC1 subblocks.
struct Split {
    /// Each subblock's decoded texels' doubled luma, as the transcoder weighs it.
    luma: [[i32; 8]; 2],
    /// Its source texels.
    src: [[[i32; 3]; 8]; 2],
    /// Its decoded texels' sums.
    sum: [[i32; 3]; 2],
    /// Its decoded texels' largest distance from their mean, in 8-bit luma.
    reach: [i32; 2],
}

impl Split {
    fn new(dec: &Block, src: &Block, flip: bool) -> Self {
        let mut s = Split {
            luma: [[0; 8]; 2],
            src: [[[0; 3]; 8]; 2],
            sum: [[0; 3]; 2],
            reach: [0; 2],
        };
        let mut n = [0; 2];
        for i in 0..16 {
            let k = second(i, flip) as usize;
            let d = dec[i];
            s.luma[k][n[k]] = d[0] as i32 * 108 + d[1] as i32 * 366 + d[2] as i32 * 38;
            for c in 0..3 {
                s.src[k][n[k]][c] = src[i][c] as i32;
                s.sum[k][c] += d[c] as i32;
            }
            n[k] += 1;
        }
        for k in 0..2 {
            let mean = s.luma[k].iter().sum::<i32>() / 8;
            s.reach[k] = s.luma[k].iter().map(|l| (l - mean).abs()).max().unwrap_or(0) / 512;
        }
        s
    }

    /// Subblock `k`'s average quantized to `0..=limit`.
    #[inline(always)]
    fn average(&self, k: usize, limit: i32) -> [i32; 3] {
        self.sum[k].map(|s| (s * limit + 1020) / 2040)
    }

    /// The squared error against the source of subblock `k` with 8-bit base `base`, its selectors
    /// picked by luma.
    #[inline(always)]
    fn error(&self, k: usize, base: [i32; 3], inten: usize) -> i32 {
        let colors = modifiers(inten).map(|m| base.map(|v| (v + m).clamp(0, 255)));
        let y = colors.map(|c| c[0] * 54 + c[1] * 183 + c[2] * 19);
        let t = [y[0] + y[1], y[1] + y[2], y[2] + y[3]];
        let mut e = 0;
        for i in 0..8 {
            let l = self.luma[k][i];
            let c = &colors[(l >= t[0]) as usize + (l >= t[1]) as usize + (l >= t[2]) as usize];
            let s = &self.src[k][i];
            e += (c[0] - s[0]).pow(2) + (c[1] - s[1]).pow(2) + (c[2] - s[2]).pow(2);
        }
        e
    }

    /// The best of the tables `tries` around the one whose largest modifier is nearest the
    /// texels' reach: (error, table).
    fn table(&self, k: usize, base: [i32; 3], spread: usize) -> (i32, u8) {
        let near = (0..8)
            .min_by_key(|&t| (MODIFIERS[t][1] - self.reach[k]).abs())
            .unwrap_or(0);
        (near.saturating_sub(spread)..=(near + spread).min(7))
            .map(|t| (self.error(k, base, t), t as u8))
            .min()
            .unwrap_or((i32::MAX, 0))
    }
}

/// The second base color of a differential block, its distance from the first clamped to what the
/// block can hold.
#[inline(always)]
fn within_delta(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]).clamp(-4, 3))
}

impl Hints {
    /// The hints of a constant-color block: the ETC1 block nearest `c`.
    pub fn solid(c: Rgba) -> Self {
        /// Per color space, table and modifier: each value's best base and its squared error.
        type Table = Vec<[(u8, u16); 256]>;
        static T: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
        let t = T.get_or_init(|| {
            (0..64usize)
                .map(|k| {
                    let (diff, m) = (k >= 32, modifiers(k >> 2 & 7)[k & 3]);
                    std::array::from_fn(|v| {
                        (0..if diff { 32 } else { 16 })
                            .map(|b| {
                                let e = (widen(b, diff) + m).clamp(0, 255) - v as i32;
                                ((e * e).min(65535) as u16, b as u8)
                            })
                            .min()
                            .map_or((0, 0), |(e, b)| (b, e))
                    })
                })
                .collect()
        });
        let (_, k) = (0..64usize)
            .map(|k| ((0..3).map(|i| t[k][c[i] as usize].1 as u32).sum::<u32>(), k))
            .min()
            .unwrap_or((0, 0));
        Hints {
            etc1_diff: k >= 32,
            etc1_inten: [(k >> 2 & 7) as u8; 2],
            solid_sel: (k & 3) as u8,
            solid_rgb: std::array::from_fn(|i| t[k][c[i] as usize].0),
            ..Hints::default()
        }
    }

    /// The squared errors against `src` of the ETC1 color and (for modes with alpha) the EAC alpha a
    /// transcoder makes of `u` with these hints; `u` decodes to `dec`.
    pub fn error(&self, u: &Uastc, dec: &Block, src: &Block) -> (u32, u32) {
        let md = u.info();
        let s = Split::new(dec, src, self.etc1_flip);
        let limit = if self.etc1_diff { 31 } else { 15 };
        let [a, b] = std::array::from_fn(|k| {
            let v = s.average(k, limit);
            if md.long_hints {
                biased(v, self.etc1_bias, limit, k)
            } else {
                v
            }
        });
        let b = if self.etc1_diff { within_delta(a, b) } else { b };
        let e =
            |k: usize, c: [i32; 3]| s.error(k, c.map(|v| widen(v, self.etc1_diff)), self.etc1_inten[k] as usize) as u32;
        let eac = if md.has_alpha() {
            let (dec, src) = (dec.map(|p| p[3]), src.map(|p| p[3]));
            let (lo, hi) = range_of(&dec);
            if lo == hi {
                src.iter().map(|&v| (v as i32 - lo as i32).pow(2) as u32).sum()
            } else {
                let t = (self.etc2 & 15) as usize;
                eac_error(&dec, &src, t, eac_base(lo, hi, t), (self.etc2 >> 4).max(1) as i32)
            }
        } else {
            0
        };
        (e(0, a) + e(1, b), eac)
    }

    /// The best hints for `u` (not a [`SOLID`] block), which decodes to `dec`
    /// ([`Uastc::decode_reference`]) and stands for `src`.
    pub fn choose(u: &Uastc, dec: &Block, src: &Block, effort: u8) -> Self {
        let md = u.info();
        let mut h = Hints::default();
        let fixed = if md.long_hints { NEUTRAL } else { u8::MAX };
        // Steps for one subblock's average: `u8::MAX` is a mode without the bias field.
        let color = |s: &Split, k: usize, diff: bool, bias: u8| -> [i32; 3] {
            let limit = if diff { 31 } else { 15 };
            let avg = s.average(k, limit);
            if bias == u8::MAX {
                return avg;
            }
            let d = &steps()[bias as usize][k];
            std::array::from_fn(|c| step(avg[c], d[c] as i32, limit))
        };
        let bases = |s: &Split, diff: bool, bias: u8| -> [[i32; 3]; 2] {
            let (a, b) = (color(s, 0, diff, bias), color(s, 1, diff, bias));
            let b = if diff { within_delta(a, b) } else { b };
            [a, b].map(|c| c.map(|v| widen(v, diff)))
        };
        let spread = match effort {
            0..=2 => 0,
            3..=7 => 1,
            _ => 7,
        };
        let splits = [false, true].map(|flip| Split::new(dec, src, flip));
        // Every split and color space with the neutral bias.
        let mut ways: [(i32, usize, bool, [u8; 2]); 4] = std::array::from_fn(|i| {
            let (flip, diff) = (i >> 1, i & 1 != 0);
            let s = &splits[flip];
            let b = bases(s, diff, fixed);
            let (e0, t0) = s.table(0, b[0], spread);
            let (e1, t1) = s.table(1, b[1], spread);
            (e0 + e1, flip, diff, [t0, t1])
        });
        ways.sort_unstable();
        let mut best = (ways[0].0, ways[0].1, ways[0].2, ways[0].3, NEUTRAL);
        if md.long_hints {
            let (keep, retable) = match effort {
                0..=1 => (0, false),
                2..=6 => (1, false),
                7..=8 => (2, true),
                _ => (4, true),
            };
            for &(_, flip, diff, tables) in &ways[..keep] {
                let s = &splits[flip];
                for bias in (0..32u8).filter(|&b| b != NEUTRAL) {
                    let b = bases(s, diff, bias);
                    let mut e = 0;
                    let mut t = tables;
                    for k in 0..2 {
                        if e >= best.0 {
                            break;
                        }
                        let (ek, tk) = if retable {
                            s.table(k, b[k], spread)
                        } else {
                            (s.error(k, b[k], tables[k] as usize), tables[k])
                        };
                        e += ek;
                        t[k] = tk;
                    }
                    if e < best.0 {
                        best = (e, flip, diff, t, bias);
                    }
                }
            }
            h.etc1_bias = best.4;
        }
        h.etc1_flip = best.1 == 1;
        h.etc1_diff = best.2;
        h.etc1_inten = best.3;
        if md.has_alpha() {
            h.etc2 = eac(&dec.map(|p| p[3]), &src.map(|p| p[3]), effort);
        }
        h
    }
}

/// The EAC base the transcoder pairs with a table for alpha from `lo` to `hi`: the table's zero
/// lands where its extremes would reach both.
#[inline(always)]
fn eac_base(lo: u8, hi: u8, table: usize) -> i32 {
    let t = &TABLES[table];
    let f = (-t[3]) as f32 / (t[7] - t[3]) as f32;
    let (lo, hi) = (lo as f32, hi as f32);
    (lo + (hi - lo) * f).round() as i32
}

fn range_of(a: &[u8; 16]) -> (u8, u8) {
    a.iter().fold((255, 0), |(l, h), &v| (v.min(l), v.max(h)))
}

/// The squared error against `src` of an EAC block whose selectors are the nearest to `dec`.
#[inline(always)]
fn eac_error(dec: &[u8; 16], src: &[u8; 16], table: usize, base: i32, mult: i32) -> u32 {
    let vals = TABLES[table].map(|x| (base + x * mult).clamp(0, 255));
    let mut e = 0u32;
    for (&d, &s) in dec.iter().zip(src) {
        // The nearest value to the decoded alpha, the lowest index on ties.
        let pick = vals
            .iter()
            .enumerate()
            .map(|(j, &v)| (v - d as i32).abs() << 3 | j as i32)
            .fold(i32::MAX, i32::min);
        e += (vals[(pick & 7) as usize] - s as i32).pow(2) as u32;
    }
    e
}

/// The table and multiplier hint for decoded alpha `dec` standing for `src`.
fn eac(dec: &[u8; 16], src: &[u8; 16], effort: u8) -> u8 {
    let (lo, hi) = range_of(dec);
    if lo == hi {
        // The transcoder writes flat alpha without the hint; the multiplier must not be 0.
        return 1 << 4 | FLAT_TABLE;
    }
    let reach = if effort >= 5 { 1 } else { 0 };
    let mut best = (u32::MAX, 0u8);
    for t in 0..16 {
        let base = eac_base(lo, hi, t);
        let width = TABLES[t][7] - TABLES[t][3];
        let near = ((hi - lo) as i32 + width / 2) / width;
        for m in (near - reach).max(1)..=(near + reach).clamp(1, 15) {
            let e = eac_error(dec, src, t, base, m);
            if e < best.0 {
                best = (e, (m as u8) << 4 | t as u8);
            }
        }
    }
    best.1
}

/// Column-major position of raster texel `i`, as ETC orders its selectors.
#[inline(always)]
fn column_major(i: usize) -> usize {
    (i & 3) * 4 + (i >> 2)
}

/// The ETC1 block a transcoder makes of `u` by its hints.
pub fn etc1_block(u: &Uastc) -> [u8; 8] {
    let h = &u.hints;
    let head = |b: [[i32; 3]; 2]| -> [u8; 4] {
        let mut o = [0u8; 4];
        for c in 0..3 {
            o[c] = if h.etc1_diff {
                (b[0][c] << 3 | ((b[1][c] - b[0][c]) & 7)) as u8
            } else {
                (b[0][c] << 4 | b[1][c]) as u8
            };
        }
        o[3] = h.etc1_inten[0] << 5 | h.etc1_inten[1] << 2 | (h.etc1_diff as u8) << 1 | h.etc1_flip as u8;
        o
    };
    // ETC1's selector codes of the modifiers, ascending.
    const CODE: [u32; 4] = [3, 2, 0, 1];
    let mut sel = 0u32;
    let bases;
    if u.mode == SOLID {
        let c = h.solid_rgb.map(|v| v as i32);
        bases = [c, c];
        let code = CODE[h.solid_sel as usize];
        sel = (code >> 1) * 0xFFFF_0000 | (code & 1) * 0xFFFF;
        let mut o = head(bases);
        o[3] = h.etc1_inten[0] << 5 | h.etc1_inten[0] << 2 | (h.etc1_diff as u8) << 1;
        return join(o, sel);
    }
    let mut dec: Block = [[0; 4]; 16];
    u.decode_reference(&mut dec);
    let s = Split::new(&dec, &dec, h.etc1_flip);
    let limit = if h.etc1_diff { 31 } else { 15 };
    let mut b: [[i32; 3]; 2] = std::array::from_fn(|k| {
        let a = s.average(k, limit);
        if u.info().long_hints {
            biased(a, h.etc1_bias, limit, k)
        } else {
            a
        }
    });
    if h.etc1_diff {
        b[1] = within_delta(b[0], b[1]);
    }
    bases = b;
    let mut n = [0; 2];
    for i in 0..16 {
        let k = second(i, h.etc1_flip) as usize;
        let base = bases[k].map(|v| widen(v, h.etc1_diff));
        let y = modifiers(h.etc1_inten[k] as usize).map(|m| {
            let c = base.map(|v| (v + m).clamp(0, 255));
            c[0] * 54 + c[1] * 183 + c[2] * 19
        });
        let l = s.luma[k][n[k]];
        n[k] += 1;
        let code = CODE[(0..3).filter(|&j| l >= y[j] + y[j + 1]).count()];
        let p = column_major(i);
        sel |= (code & 1) << p | (code >> 1) << (p + 16);
    }
    join(head(bases), sel)
}

fn join(head: [u8; 4], sel: u32) -> [u8; 8] {
    let mut o = [0u8; 8];
    o[..4].copy_from_slice(&head);
    o[4..].copy_from_slice(&sel.to_be_bytes());
    o
}

/// The ETC2 EAC alpha block a transcoder makes of `u` by its hints.
pub fn eac_block(u: &Uastc) -> [u8; 8] {
    let mut dec: Block = [[0; 4]; 16];
    u.decode_reference(&mut dec);
    let a = dec.map(|p| p[3]);
    let (lo, hi) = range_of(&a);
    let (base, hint) = if lo == hi {
        (lo as i32, 1 << 4 | FLAT_TABLE)
    } else {
        (eac_base(lo, hi, (u.hints.etc2 & 15) as usize), u.hints.etc2)
    };
    let (table, m) = (&TABLES[(hint & 15) as usize], (hint >> 4) as i32);
    let mut sel = 0u64;
    for (i, &v) in a.iter().enumerate() {
        let j = (0..8)
            .min_by_key(|&j| ((base + table[j] * m).clamp(0, 255) - v as i32).abs())
            .unwrap_or(0);
        sel |= (j as u64) << (45 - 3 * column_major(i));
    }
    let mut o = [0u8; 8];
    o[0] = base as u8;
    o[1] = hint;
    o[2..].copy_from_slice(&sel.to_be_bytes()[2..]);
    o
}
