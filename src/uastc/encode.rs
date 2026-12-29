//! The UASTC base encoder.
//!
//! Every mode is one or more independent line fits: each subset, and in dual-plane modes each
//! plane, is a segment in the space of its channels with evenly spaced weights along it.
//! [`fit_line`] does one: a principal-axis start, rounds of weight assignment and least-squares
//! refitting, then a descent over the quantized endpoints. The modes with partitions first rank
//! their patterns by the texels' distance from each subset's best line
//! ([`crate::bc7::partition`]), and fit only the best few.
//!
//! The candidates with the least error as ASTC are then compared on ASTC and BC7 error together,
//! since the block has to do for both, and the winner gets its ETC hints ([`Hints::choose`]).

use super::hints::Hints;
use super::tables::{MODE, Mode, Pattern, Patterns, Range, SOLID, patterns, range};
use super::{Uastc, lerp};
use crate::astc::WEIGHT_UNQUANT;
use crate::bc7::partition::residuals_of;
use crate::fit::{V4, ls_endpoints, pca_endpoints};
use crate::surface::{Block, Surface, block_sse};

/// Each channel's weight in the error. A normal map's (`xy`) X is there three times and its Y once,
/// in alpha, which makes up for it.
pub(super) const fn weights(xy: bool) -> [u32; 4] {
    if xy { [1, 1, 1, 3] } else { [1; 4] }
}

/// How hard to search.
#[derive(Clone, Copy, Debug)]
struct Cfg {
    /// Least-squares rounds per fit.
    rounds: usize,
    /// Passes of the endpoint descent per fit.
    descent: usize,
    /// Patterns fitted for modes 2, 3, 4, 7 and 9.
    tops: [usize; 5],
    /// Second-plane channels tried in modes 6, 11 and 13.
    planes: usize,
    /// Whether to try the modes that rarely win: coarser weights than a similar mode has.
    rare: bool,
    /// Candidates compared on their BC7 error too.
    finalists: usize,
    /// A one-subset fit with at most this squared error ends the search.
    enough: u32,
    /// Whether the texture is a normal map with X in RGB and Y in alpha.
    xy: bool,
}

const fn cfg(effort: u8, xy: bool) -> Cfg {
    let (rounds, descent, tops, planes, rare, finalists, enough) = match effort {
        0 => (1, 0, [0, 0, 0, 0, 0], 0, false, 1, 0),
        1 => (1, 1, [1, 0, 0, 0, 1], 0, false, 1, 48),
        2 => (1, 1, [1, 0, 1, 0, 1], 1, false, 2, 32),
        3 => (2, 1, [1, 1, 1, 0, 1], 1, false, 2, 16),
        4 => (2, 1, [2, 1, 1, 1, 2], 1, true, 2, 16),
        5 => (2, 1, [2, 1, 2, 1, 2], 2, true, 3, 8),
        6 => (2, 2, [3, 2, 3, 2, 4], 3, true, 4, 4),
        7 => (3, 2, [6, 3, 6, 4, 6], 4, true, 6, 0),
        8 => (3, 3, [12, 6, 12, 8, 12], 4, true, 8, 0),
        _ => (4, 4, [30, 11, 30, 19, 30], 4, true, 12, 0),
    };
    Cfg {
        rounds,
        descent,
        tops,
        planes,
        rare,
        finalists,
        enough,
        xy,
    }
}

/// The texels and channels of one fit.
struct Points {
    n: usize,
    dims: usize,
    /// By channel, then point.
    v: [[i32; 16]; 4],
    f: [V4; 16],
    /// Each channel's error weight: 3 for luminance and a normal map's Y, 1 otherwise.
    weight: [i32; 4],
}

impl Points {
    /// The texels of `px` in subset `s` of `p`, in `channels`.
    #[inline(always)]
    fn new(px: &Block, p: &Pattern, s: usize, channels: &[usize]) -> Self {
        let mut o = Points {
            n: 0,
            dims: channels.len(),
            v: [[0; 16]; 4],
            f: [[0.0; 4]; 16],
            weight: [1; 4],
        };
        for i in 0..16 {
            if p.subset(i) == s {
                for (k, &c) in channels.iter().enumerate() {
                    o.v[k][o.n] = px[i][c] as i32;
                    o.f[o.n][k] = px[i][c] as f32;
                }
                o.n += 1;
            }
        }
        o
    }

    fn weighted(mut self, weight: [i32; 4]) -> Self {
        self.weight = weight;
        self
    }
}

/// A fitted segment: endpoints as ranks of the endpoint range, and a weight per point.
#[derive(Clone, Copy)]
struct Line {
    lo: [u8; 4],
    hi: [u8; 4],
    w: [u8; 16],
    err: u32,
}

/// The nearest weight for every point, and the summed error, exactly as decoded.
#[inline(always)]
fn assign(p: &Points, lo: &[u8; 4], hi: &[u8; 4], r: &Range, wt: &[u8; 32], levels: usize) -> Line {
    let mut pal = [[0i32; 4]; 32];
    for (j, c) in pal.iter_mut().enumerate().take(levels) {
        for k in 0..p.dims {
            c[k] = lerp(
                r.value[lo[k] as usize] as u32,
                r.value[hi[k] as usize] as u32,
                wt[j] as u32,
            ) as i32;
        }
    }
    let mut best = [i32::MAX; 16];
    let mut at = [0i32; 16];
    let mut try_level = |j: [i32; 16]| {
        let mut e = [0i32; 16];
        for k in 0..p.dims {
            for i in 0..16 {
                let d = p.v[k][i] - pal[(j[i] & 31) as usize][k];
                e[i] += d * d * p.weight[k];
            }
        }
        for i in 0..16 {
            if e[i] < best[i] {
                best[i] = e[i];
                at[i] = j[i];
            }
        }
    };
    if levels <= 8 {
        for j in 0..levels {
            try_level([j as i32; 16]);
        }
    } else {
        // The projection onto the segment, and the levels beside it.
        let (mut num, mut len) = ([0f32; 16], 0f32);
        for k in 0..p.dims {
            let (a, w) = (pal[0][k], p.weight[k] as f32);
            let d = (pal[levels - 1][k] - a) as f32;
            len += d * d * w;
            for i in 0..16 {
                num[i] += (p.v[k][i] - a) as f32 * d * w;
            }
        }
        let scale = (levels - 1) as f32 / len.max(1.0);
        let top = levels as i32 - 1;
        let near = num.map(|t| ((t * scale + 0.5) as i32).clamp(0, top));
        try_level(near);
        try_level(near.map(|j| (j - 1).max(0)));
        try_level(near.map(|j| (j + 1).min(top)));
    }
    Line {
        lo: *lo,
        hi: *hi,
        w: at.map(|j| j as u8),
        err: best[..p.n].iter().sum::<i32>() as u32,
    }
}

/// Moves each channel's quantized endpoints to the best pair within a step, for the line's weights.
/// Whether any moved.
#[inline(always)]
fn descend(p: &Points, l: &mut Line, r: &Range, wt: &[u8; 32]) -> bool {
    let mut w = [0i32; 16];
    for i in 0..p.n {
        w[i] = wt[l.w[i] as usize] as i32;
    }
    let top = r.n as i32 - 1;
    let mut moved = false;
    for k in 0..p.dims {
        let (a0, b0) = (l.lo[k] as i32, l.hi[k] as i32);
        let error = |a: i32, b: i32| {
            let (x, y) = (r.value[a as usize] as i32, r.value[b as usize] as i32);
            let mut e = 0;
            for i in 0..p.n {
                let d = p.v[k][i] - ((x * (64 - w[i]) + y * w[i] + 32) >> 6);
                e += d * d;
            }
            e
        };
        let mut best = (error(a0, b0), a0, b0);
        for a in (a0 - 1).max(0)..=(a0 + 1).min(top) {
            for b in (b0 - 1).max(0)..=(b0 + 1).min(top) {
                let e = error(a, b);
                if e < best.0 {
                    best = (e, a, b);
                }
            }
        }
        if (best.1, best.2) != (a0, b0) {
            (l.lo[k], l.hi[k]) = (best.1 as u8, best.2 as u8);
            moved = true;
        }
    }
    moved
}

/// The segment (endpoints in range `md.color_quant`, weights of `md.weight_bits`) nearest `p`.
#[inline(always)]
fn fit_line(p: &Points, md: &Mode, cfg: &Cfg) -> Line {
    let r = range(md.color_quant);
    let wt = &WEIGHT_UNQUANT[md.weight_quant as usize];
    let levels = 1usize << md.weight_bits;
    let quantize = |e: &V4| -> [u8; 4] { std::array::from_fn(|k| r.near[(e[k] + 0.5) as usize & 255]) };
    let (mut e0, mut e1) = if p.weight == [1; 4] {
        pca_endpoints(&p.f[..p.n], p.dims)
    } else {
        // Scaled so that the axis counts each channel by its weight.
        let s = p.weight.map(|w| (w as f32).sqrt());
        let f = p.f.map(|v| std::array::from_fn(|k| v[k] * s[k]));
        // `pca_endpoints` clamps to 255: scale back within it.
        let m = s.iter().fold(1f32, |a, &b| a.max(b));
        let (a, b) = pca_endpoints(&f.map(|v: V4| v.map(|x| x / m))[..p.n], p.dims);
        let back = |e: V4| -> V4 { std::array::from_fn(|k| (e[k] * m / s[k]).clamp(0.0, 255.0)) };
        (back(a), back(b))
    };
    let (mut lo, mut hi) = (quantize(&e0), quantize(&e1));
    if lo == hi {
        // The points lie within a step of the range: bracket them instead.
        for k in 0..p.dims {
            let mean = (e0[k] + e1[k]) * 0.5;
            if (r.value[lo[k] as usize] as f32) > mean {
                lo[k] = lo[k].saturating_sub(1);
            } else if (r.value[hi[k] as usize] as f32) < mean && (hi[k] as u16) + 1 < r.n {
                hi[k] += 1;
            }
        }
    }
    let mut best = assign(p, &lo, &hi, r, wt, levels);
    for _ in 0..cfg.rounds {
        if best.err == 0 {
            return best;
        }
        let t: [f32; 16] = best.w.map(|w| wt[w as usize] as f32 / 64.0);
        let Some(e) = ls_endpoints(&p.f[..p.n], &t[..p.n], p.dims) else {
            break;
        };
        (e0, e1) = e;
        (lo, hi) = (quantize(&e0), quantize(&e1));
        if (lo, hi) == (best.lo, best.hi) {
            break;
        }
        let l = assign(p, &lo, &hi, r, wt, levels);
        if l.err >= best.err {
            break;
        }
        best = l;
    }
    for _ in 0..cfg.descent {
        let mut l = best;
        if best.err == 0 || !descend(p, &mut l, r, wt) {
            break;
        }
        let l = assign(p, &l.lo, &l.hi, r, wt, levels);
        if l.err >= best.err {
            break;
        }
        best = l;
    }
    best
}

/// The best encodings so far, least error first.
struct Best {
    list: Vec<(u32, Uastc)>,
    cap: usize,
}

impl Best {
    /// Candidates with this much error or more are of no use.
    #[inline(always)]
    fn bound(&self) -> u32 {
        if self.list.len() < self.cap {
            u32::MAX
        } else {
            self.list[self.cap - 1].0
        }
    }

    fn push(&mut self, err: u32, u: Uastc) {
        if err < self.bound() {
            let at = self.list.partition_point(|x| x.0 <= err);
            self.list.truncate(self.cap - 1);
            self.list.insert(at.min(self.list.len()), (err, u));
        }
    }

    fn least(&self) -> u32 {
        self.list.first().map_or(u32::MAX, |x| x.0)
    }
}

/// Fits `mode` with `pattern` and second-plane channel `ccs`, and keeps it if it is among the best.
#[inline(always)]
fn try_mode(px: &Block, mode: u8, pattern: u8, ccs: u8, cfg: &Cfg, best: &mut Best) {
    let md = &MODE[mode as usize];
    let p = &patterns(md.patterns)[pattern as usize];
    let mut u = Uastc {
        mode,
        pattern,
        ccs,
        ep: [0; 18],
        weights: [0; 32],
        solid: [0; 4],
        hints: Hints::default(),
    };
    let r = range(md.color_quant);
    // Each plane's (source channel, stored channel).
    let mut planes: [([usize; 4], [usize; 4], usize); 2] = [([0; 4], [0; 4], 0); 2];
    let stored: &[usize] = match md.comps {
        2 => &[0, 3],
        3 => &[0, 1, 2],
        _ => &[0, 1, 2, 3],
    };
    for (k, &c) in stored.iter().enumerate() {
        let (src, dst, n) = &mut planes[(md.dual && c == ccs as usize) as usize];
        (src[*n], dst[*n]) = (c, k);
        *n += 1;
    }
    let count = 1 + md.dual as usize;
    let bound = best.bound();
    let mut err = 0;
    for s in 0..md.subsets() {
        for (pl, (src, dst, n)) in planes.iter().enumerate().take(count) {
            let mut pts = Points::new(px, p, s, &src[..*n]);
            if cfg.xy || (md.comps == 2 && pl == 0) {
                let w = weights(cfg.xy);
                pts = pts.weighted(std::array::from_fn(|k| match src[k] {
                    _ if k >= *n => 1,
                    // Luminance stands for three channels.
                    0 if md.comps == 2 => 3,
                    c => w[c] as i32,
                }));
            }
            let l = fit_line(&pts, md, cfg);
            err += l.err;
            if err >= bound {
                return;
            }
            for k in 0..*n {
                let at = Uastc::at(md, s, dst[k]);
                u.ep[at] = r.code[l.lo[k] as usize];
                u.ep[at + 1] = r.code[l.hi[k] as usize];
            }
            for (j, i) in (0..16).filter(|&i| p.subset(i) == s).enumerate() {
                u.weights[i * count + pl] = l.w[j];
            }
        }
    }
    best.push(err, u);
}

/// The `top` patterns of `kind` whose subsets lie closest to lines, for weights of `levels`.
fn rank(px: &Block, kind: Patterns, dims: usize, levels: u32, top: usize) -> Vec<u8> {
    /// The patterns as [`residuals_of`] takes them, the last repeated to fill a batch.
    fn codes(kind: Patterns) -> &'static [u32] {
        static T: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();
        let t = T.get_or_init(|| {
            [Patterns::Two, Patterns::Three, Patterns::Seven].map(|k| {
                let mut v: Vec<u32> = patterns(k)
                    .iter()
                    .map(|p| {
                        if k == Patterns::Three {
                            p.codes
                        } else {
                            (0..16).fold(0, |m, i| m | (p.subset(i) as u32) << i)
                        }
                    })
                    .collect();
                while !v.len().is_multiple_of(8) {
                    v.push(v[v.len() - 1]);
                }
                v
            })
        });
        match kind {
            Patterns::Three => &t[1],
            Patterns::Seven => &t[2],
            _ => &t[0],
        }
    }
    let n = patterns(kind).len();
    if top >= n {
        return (0..n as u8).collect();
    }
    let ns = if kind == Patterns::Three { 3 } else { 2 };
    let f = residuals_of(px, ns, dims, codes(kind));
    let step = 1.0 / (levels - 1) as f32;
    // A uniform error within a step has variance step² / 12.
    let score = |i: u8| f.residual[i as usize] + f.lambda[i as usize] * step * step / 3.0;
    let mut order: Vec<u8> = (0..n as u8).collect();
    order.sort_by(|&a, &b| score(a).total_cmp(&score(b)));
    order.truncate(top);
    order
}

/// The color channels in the order worth a second weight plane: least explained by the others
/// first.
fn plane_order(px: &Block, alpha: bool) -> [u8; 4] {
    let dims = if alpha { 4 } else { 3 };
    let pts: [V4; 16] = px.map(|p| p.map(|v| v as f32));
    let (_, cov) = crate::fit::mean_cov(&pts, 4);
    // What a channel's own plane saves: its variance, less what its strongest partner predicts.
    let own = |c: usize| {
        let shared = (0..dims)
            .filter(|&d| d != c)
            .map(|d| cov[c][d] * cov[c][d] / cov[d][d].max(1e-3))
            .fold(0f32, f32::max);
        cov[c][c] - shared
    };
    let mut o = [0u8, 1, 2, 3];
    o[..dims].sort_by(|&a, &b| own(b as usize).total_cmp(&own(a as usize)));
    o
}

/// The block's fields, hints included.
#[inline(always)]
fn encode_fields(px: &Block, effort: u8, xy: bool) -> Uastc {
    if px.iter().all(|p| *p == px[0]) {
        return Uastc::solid(px[0]);
    }
    let cfg = cfg(effort, xy);
    let mut best = Best {
        list: Vec::with_capacity(cfg.finalists + 1),
        cap: cfg.finalists,
    };
    let alpha = px.iter().any(|p| p[3] != 255);
    let gray = px.iter().all(|p| p[0] == p[1] && p[1] == p[2]);
    let mut go = |mode: u8, pattern: u8, ccs: u8| try_mode(px, mode, pattern, ccs, &cfg, &mut best);
    if alpha {
        if gray {
            go(15, 0, 3);
            go(17, 0, 3);
        }
        go(10, 0, 3);
        go(12, 0, 3);
        if cfg.rare {
            go(14, 0, 3);
        }
        for &c in &plane_order(px, true)[..cfg.planes.max(1)] {
            go(11, 0, c);
            if cfg.rare {
                go(13, 0, c);
            }
        }
    } else {
        go(0, 0, 3);
        go(18, 0, 3);
        if cfg.rare {
            go(5, 0, 3);
            go(1, 0, 3);
        }
        for &c in &plane_order(px, false)[..cfg.planes.min(3)] {
            go(6, 0, c);
        }
    }
    if best.least() > cfg.enough {
        let mut split = |mode: u8, top: usize| {
            let md = &MODE[mode as usize];
            if top > 0 {
                let dims = if md.has_alpha() { 4 } else { 3 };
                for k in rank(px, md.patterns, dims, 1 << md.weight_bits, top) {
                    try_mode(px, mode, k, 3, &cfg, &mut best);
                }
            }
        };
        let [two, three, four, seven, nine] = cfg.tops;
        if alpha {
            split(9, nine);
            if gray {
                split(16, nine);
            }
        } else {
            split(2, two);
            split(3, three);
            split(4, four);
            split(7, seven);
        }
    }
    // The winner is the best for ASTC and BC7 together.
    let mut dec: Block = [[0; 4]; 16];
    let pick = if best.list.len() > 1 {
        (0..best.list.len())
            .min_by_key(|&i| {
                let (e, u) = &best.list[i];
                crate::bc7::decode_block(&u.to_bc7(), &mut dec);
                *e as u64 + block_sse(px, &dec, &weights(xy))
            })
            .unwrap_or(0)
    } else {
        0
    };
    let mut u = best.list[pick].1.canonical();
    u.decode_reference(&mut dec);
    u.hints = Hints::choose(&u, &dec, px, effort);
    u
}

/// Encodes one block. `xy` says it is of a normal map with X in red, green and blue and Y in alpha,
/// whose errors count alike.
pub fn encode_block(px: &Block, effort: u8, xy: bool) -> [u8; 16] {
    encode_fields(px, effort, xy).pack()
}

/// Re-fits the endpoints of `u` to `px`, its mode, pattern and weights kept: the fields and the
/// squared error by [`weights`], or `None` for a [`SOLID`] block.
#[inline(always)]
pub(super) fn refit(u: &Uastc, px: &Block, xy: bool) -> Option<(Uastc, u32)> {
    if u.mode == SOLID {
        return None;
    }
    let md = u.info();
    if md.comps == 2 && !px.iter().all(|t| t[0] == t[1] && t[1] == t[2]) {
        // Luminance blocks only stand for gray texels.
        return None;
    }
    let p = u.partition();
    let r = range(md.color_quant);
    let wt = &WEIGHT_UNQUANT[md.weight_quant as usize];
    let count = 1 + md.dual as usize;
    let mut o = *u;
    let mut err = 0u32;
    for s in 0..md.subsets() {
        for k in 0..md.comps as usize {
            let c = if md.comps == 2 { k * 3 } else { k };
            let pl = (md.dual && c == u.ccs as usize) as usize;
            let mut pts = Points::new(px, p, s, &[c]);
            let mut l = Line {
                lo: [0; 4],
                hi: [0; 4],
                w: [0; 16],
                err: 0,
            };
            for (j, i) in (0..16).filter(|&i| p.subset(i) == s).enumerate() {
                l.w[j] = u.weights[i * count + pl];
            }
            let t: [f32; 16] = l.w.map(|w| wt[w as usize] as f32 / 64.0);
            // One weight throughout: a flat subset, both endpoints its mean.
            let (a, b) = ls_endpoints(&pts.f[..pts.n], &t[..pts.n], 1).unwrap_or_else(|| {
                let m = pts.f[..pts.n].iter().map(|v| v[0]).sum::<f32>() / pts.n as f32;
                ([m; 4], [m; 4])
            });
            let near = |v: f32| r.near[(v + 0.5) as usize & 255];
            (l.lo[0], l.hi[0]) = (near(a[0]), near(b[0]));
            descend(&pts, &mut l, r, wt);
            let (x, y) = (r.value[l.lo[0] as usize] as u32, r.value[l.hi[0] as usize] as u32);
            pts.weight[0] = if md.comps == 2 && k == 0 {
                3
            } else {
                weights(xy)[c] as i32
            };
            for j in 0..pts.n {
                let d = pts.v[0][j] - lerp(x, y, wt[l.w[j] as usize] as u32) as i32;
                err += (d * d * pts.weight[0]) as u32;
            }
            let at = Uastc::at(md, s, k);
            o.ep[at] = r.code[l.lo[0] as usize];
            o.ep[at + 1] = r.code[l.hi[0] as usize];
        }
    }
    if md.comps == 3 {
        err += px.iter().map(|t| (255 - t[3] as u32).pow(2)).sum::<u32>() * weights(xy)[3];
    }
    Some((o, err))
}

/// Re-picks the weights of `u` for `px`, its mode, pattern and endpoints kept: the fields and the
/// squared error by [`weights`], or `None` where an anchor would need a weight that cannot be stored, or for a
/// [`SOLID`] block.
#[inline(always)]
pub(super) fn reweight(u: &Uastc, ends: &[[[u8; 4]; 2]; 3], px: &Block, xy: bool) -> Option<(Uastc, u32)> {
    if u.mode == SOLID {
        return None;
    }
    let md = u.info();
    let p = u.partition();
    let wt = &WEIGHT_UNQUANT[md.weight_quant as usize];
    let levels = 1usize << md.weight_bits;
    let count = 1 + md.dual as usize;
    let mut o = *u;
    let mut err = 0u32;
    // Which channels each plane drives.
    let ccs = if md.dual { u.ccs as usize } else { 4 };
    let drives: [[i32; 4]; 2] = [
        std::array::from_fn(|c| if c == ccs { 0 } else { weights(xy)[c] as i32 }),
        std::array::from_fn(|c| if c == ccs { weights(xy)[c] as i32 } else { 0 }),
    ];
    let mut pal = [[[0i32; 4]; 32]; 3];
    for (s, pal) in pal.iter_mut().enumerate().take(md.subsets()) {
        let [a, b] = &ends[s];
        for j in 0..levels {
            pal[j] = std::array::from_fn(|c| lerp(a[c] as u32, b[c] as u32, wt[j] as u32) as i32);
        }
    }
    for pl in 0..count {
        for i in 0..16 {
            let s = p.subset(i);
            // An anchor's weight has no top bit.
            let n = if p.is_anchor(md.subsets(), i) {
                levels / 2
            } else {
                levels
            };
            let t = px[i].map(|v| v as i32);
            let mut best = i32::MAX;
            for (j, q) in pal[s][..n].iter().enumerate() {
                let mut e = 0;
                for c in 0..4 {
                    e += (t[c] - q[c]).pow(2) * drives[pl][c];
                }
                best = best.min(e << 5 | j as i32);
            }
            o.weights[i * count + pl] = (best & 31) as u8;
            err += (best >> 5) as u32;
        }
    }
    Some((o, err))
}

#[inline(always)]
fn encode_span(surface: &Surface, first: usize, out: &mut [u8], effort: u8, xy: bool) {
    let bw = surface.blocks_x() as usize;
    for (k, o) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let i = first + k;
        let px = surface.read_block((i % bw) as u32, (i / bw) as u32);
        *o = encode_fields(&px, effort, xy).pack();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn encode_span_avx2(surface: &Surface, first: usize, out: &mut [u8], effort: u8, xy: bool) {
    encode_span(surface, first, out, effort, xy);
}

/// Encodes a whole surface; returns raw 16-byte blocks in raster order. `xy` as in [`encode_block`].
pub fn encode_surface(surface: &Surface, effort: u8, xy: bool) -> Vec<u8> {
    use rayon::prelude::*;
    const SPAN: usize = 128;
    let mut out = vec![0u8; surface.block_count() * 16];
    let lvl = crate::simd::level();
    out.par_chunks_mut(SPAN * 16).enumerate().for_each(|(ci, o)| match lvl {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` returns Avx2 only when the CPU reports AVX2 and FMA.
        crate::simd::Level::Avx2 => unsafe { encode_span_avx2(surface, ci * SPAN, o, effort, xy) },
        _ => encode_span(surface, ci * SPAN, o, effort, xy),
    });
    out
}
