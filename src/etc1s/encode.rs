//! The ETC1S encoder: entropy-constrained vector quantization.
//!
//! What a block costs depends on every other block: an endpoint or selector index is cheap when it
//! is common, when the blocks beside it use it, and when its codebook entry is shared. So the
//! encoder starts from each block's best ETC1S encoding, with as many codes as that takes, and
//! repeats two steps, both minimizing `error / 16 + λ · bits` over the texture:
//!
//! 1. each block takes the code that costs it least, given how common the codes are now and what
//!    its neighbors use;
//! 2. each code moves to the best value for the blocks that took it, and codes nobody took go.
//!
//! First for the endpoints alone, each block free to use any selectors; then for the selectors;
//! then for both together, with bit costs measured on the actual coder ([`Rates`]). λ alone sets
//! the codebooks' sizes.
//!
//! Three things keep the searches fast. The error of a block with an endpoint is, clamping aside,
//! a chroma term plus a term of the average channel, which gives a cheap lower bound for the whole
//! codebook. A selector pattern's error is four table lookups, one per row of texels. And the best
//! value of a code follows in closed form from a few sums over its blocks.

use super::codec::{DELTA, History, LEFT, MAX_CODES, Rates, Slice, UP, UP_LEFT, order};
use super::{Endpoint, OPAQUE, Selectors, block_bytes, steps};
use crate::rdo::RdoParams;
use crate::surface::{Block, Surface};
use rayon::prelude::*;
use std::collections::HashMap;

/// Bits a codebook entry takes, shared by its users.
const ENDPOINT_ENTRY: f32 = 14.0;
const SELECTOR_ENTRY: f32 = 22.0;
/// Bits of an endpoint a neighbor has, before there are slices to measure.
const NEIGHBOR: f32 = 1.5;
/// Block rows one task takes, in order; the blocks above its first row are those of the last pass.
const TASK_ROWS: usize = 8;
/// An error no block reaches.
const FAR: f32 = 1e30;

/// How hard to search.
#[derive(Clone, Copy, Debug)]
struct Cfg {
    /// Passes over the endpoints alone, the selectors alone, and both.
    endpoint_passes: usize,
    selector_passes: usize,
    joint_passes: usize,
    /// Endpoints whose selectors are searched per block in a joint pass, the neighbors' aside.
    tries: usize,
}

const fn cfg(effort: u8) -> Cfg {
    let (endpoint_passes, selector_passes, joint_passes, tries) = match effort {
        0 => (1, 2, 1, 1),
        1 | 2 => (2, 2, 1, 1),
        3 | 4 => (3, 3, 1, 2),
        5 | 6 => (4, 3, 2, 3),
        7 | 8 => (5, 4, 3, 6),
        _ => (8, 6, 5, 12),
    };
    Cfg {
        endpoint_passes,
        selector_passes,
        joint_passes,
        tries,
    }
}

/// One block of one plane: its texels by channel, and what the searches need of them.
struct Src {
    v: [[i32; 16]; 3],
    mean: [f32; 3],
    /// Weight of its squared error in the score.
    w: f32,
    /// The least squared error any endpoint gives it, and that endpoint.
    least: i32,
    own: Endpoint,
}

/// Squared errors of each texel by selector.
type Table = [[i32; 16]; 4];

#[inline(always)]
fn table(b: &Src, e: Endpoint) -> Table {
    let colors = e.colors();
    let mut t = [[0i32; 16]; 4];
    for (t, c) in t.iter_mut().zip(&colors) {
        for k in 0..3 {
            for i in 0..16 {
                let d = b.v[k][i] - c[k];
                t[i] += d * d;
            }
        }
    }
    t
}

/// The error of `t` with each texel's best selector.
#[inline(always)]
fn least(t: &Table) -> i32 {
    let mut e = 0;
    for i in 0..16 {
        e += t[0][i].min(t[1][i]).min(t[2][i]).min(t[3][i]);
    }
    e
}

/// Each texel's best selector.
#[inline(always)]
fn best_selectors(t: &Table) -> Selectors {
    let mut s = 0u32;
    for i in 0..16 {
        let k = (0..4).min_by_key(|&k| t[k][i]).unwrap_or(0);
        s |= (k as u32) << (2 * i);
    }
    Selectors(s)
}

/// The errors of each row of texels by the byte of its selectors.
type Rows = [[i32; 256]; 4];

#[inline(always)]
fn rows(t: &Table) -> Rows {
    let mut out = [[0i32; 256]; 4];
    for (y, out) in out.iter_mut().enumerate() {
        let pair = |x: usize| -> [i32; 16] { std::array::from_fn(|b| t[b & 3][y * 4 + x] + t[b >> 2][y * 4 + x + 1]) };
        let (lo, hi) = (pair(0), pair(2));
        for (h, out) in hi.iter().zip(out.as_chunks_mut::<16>().0) {
            for (o, l) in out.iter_mut().zip(&lo) {
                *o = l + h;
            }
        }
    }
    out
}

#[inline(always)]
fn row_error(r: &Rows, s: Selectors) -> i32 {
    let [a, b, c, d] = s.0.to_le_bytes();
    r[0][a as usize] + r[1][b as usize] + r[2][c as usize] + r[3][d as usize]
}

/// A block's best ETC1S encoding on its own: for each table, a few rounds of picking selectors and
/// solving for the base color, from the block's mean and, if `thorough`, from both sides of it.
fn fit(b: &Src, thorough: bool) -> (i32, Endpoint) {
    let mut best = (i32::MAX, Endpoint::default());
    let starts: &[f32] = if thorough { &[0.0, 0.5, -0.5] } else { &[0.0] };
    for inten in 0..8usize {
        let m = steps(inten);
        // Base colors tried with this table: the rounds from different starts soon meet.
        let mut tried = [[255u8; 3]; 9];
        let mut n = 0;
        for &start in starts {
            let mut shift = start * m[3] as f32;
            for _ in 0..3 {
                let rgb = b
                    .mean
                    .map(|v| ((v + shift) * (31.0 / 255.0) + 0.5).clamp(0.0, 31.0) as u8);
                if tried[..n].contains(&rgb) {
                    break;
                }
                tried[n] = rgb;
                n += 1;
                let e = Endpoint {
                    rgb,
                    inten: inten as u8,
                };
                let t = table(b, e);
                let err = least(&t);
                if err < best.0 {
                    best = (err, e);
                }
                // With these selectors, the base is the mean less the mean modifier.
                let s = best_selectors(&t);
                shift = -(0..16).map(|i| m[s.get(i)]).sum::<i32>() as f32 / 16.0;
            }
        }
    }
    best
}

/// The plane's blocks as the encoder sees them.
fn sources(blocks: &[Block], row: usize, alpha: bool, thorough: bool, p: &RdoParams) -> Vec<Src> {
    // Alpha is one channel, and its plane counts it three times.
    let share = if alpha { 1.0 / 3.0 } else { 1.0 };
    let weigh = if alpha { [0, 0, 0, 1] } else { [1, 1, 1, 0] };
    let p = RdoParams { row, ..*p };
    let smooth = crate::rdo::smooth_map(blocks, &weigh, &p);
    blocks
        .par_iter()
        .enumerate()
        .map(|(i, px)| {
            let v: [[i32; 16]; 3] =
                std::array::from_fn(|c| std::array::from_fn(|k| px[k][if alpha { 3 } else { c }] as i32));
            let f = smooth
                .as_ref()
                .map_or_else(|| crate::rdo::smooth_factor(px, &weigh, &p), |m| m[i]);
            let mut b = Src {
                v,
                mean: v.map(|c| c.iter().sum::<i32>() as f32 / 16.0),
                w: share * f / 16.0,
                least: 0,
                own: Endpoint::default(),
            };
            (b.least, b.own) = fit(&b, thorough);
            b
        })
        .collect()
}

/// A plane's place in the block list.
#[derive(Clone, Copy)]
struct Span {
    first: usize,
    nx: usize,
    ny: usize,
}

/// The encoding so far: codebooks, and each block's codes.
struct State<'a> {
    src: &'a [Src],
    spans: &'a [Span],
    lambda: f32,
    endpoints: Vec<Endpoint>,
    selectors: Vec<Selectors>,
    e: Vec<u16>,
    s: Vec<u16>,
}

/// How many blocks use each code.
fn usage(codes: usize, at: &[u16]) -> Vec<u32> {
    let mut n = vec![0u32; codes];
    for &c in at {
        n[c as usize] += 1;
    }
    n
}

/// Drops the codes no block has and renumbers `at`.
fn compact<T: Copy>(codes: &mut Vec<T>, at: &mut [u16]) {
    let n = usage(codes.len(), at);
    let mut place = vec![0u16; codes.len()];
    let mut out = Vec::with_capacity(codes.len());
    for (k, &c) in codes.iter().enumerate() {
        if n[k] > 0 {
            place[k] = out.len() as u16;
            out.push(c);
        }
    }
    for c in at.iter_mut() {
        *c = place[*c as usize];
    }
    *codes = out;
}

/// Makes equal codes one.
fn merge<T: Copy + Eq + std::hash::Hash>(codes: &mut Vec<T>, at: &mut [u16]) {
    let mut first: HashMap<T, u16> = HashMap::with_capacity(codes.len());
    let place: Vec<u16> = (0..)
        .zip(codes.iter())
        .map(|(k, &c)| *first.entry(c).or_insert(k))
        .collect();
    for c in at.iter_mut() {
        *c = place[*c as usize];
    }
    compact(codes, at);
}

/// What an index costs before there are slices to measure: by how common its code is, plus its
/// share of the code's entry. A block that would join a code counts itself among its users.
struct Shares {
    own: Vec<f32>,
    joined: Vec<f32>,
    n: Vec<u32>,
}

impl Shares {
    fn new(n: Vec<u32>, entry: f32) -> Self {
        let total = n.iter().sum::<u32>().max(1) as f32;
        let bits = |c: u32| (total / c.max(1) as f32).log2() + entry / c.max(1) as f32;
        Shares {
            own: n.iter().map(|&c| bits(c)).collect(),
            joined: n.iter().map(|&c| bits(c + 1)).collect(),
            n,
        }
    }

    /// Bits of code `to` for a block that has code `from`. Of two codes as rare as each other only
    /// the later gives way, or their blocks would swap for ever.
    #[inline(always)]
    fn bits(&self, from: usize, to: usize) -> f32 {
        if from == to || (self.n[to] == self.n[from] && to > from) {
            self.own[to]
        } else {
            self.joined[to]
        }
    }
}

/// The endpoint codebook laid out for the bound on a block's error.
struct Bounds {
    rgb: [Vec<f32>; 3],
    /// The largest modifier.
    reach: Vec<f32>,
}

impl Bounds {
    fn new(codes: &[Endpoint]) -> Self {
        let ch = |c: usize| codes.iter().map(|e| e.base()[c] as f32).collect();
        Bounds {
            rgb: [ch(0), ch(1), ch(2)],
            reach: codes.iter().map(|e| steps(e.inten as usize)[3] as f32).collect(),
        }
    }

    /// For every code, the least squared error it can give `b`: the distance of the means, less what
    /// the modifiers can make up. (Slightly too much where clamping bends a code's colors, so a
    /// search can miss a code there; it never misjudges one it looks at.)
    #[inline(always)]
    fn fill(&self, b: &Src, out: &mut Vec<f32>) {
        out.clear();
        let [r, g, bl] = &self.rgb;
        let m = b.mean;
        out.extend(
            r.iter()
                .zip(g)
                .zip(bl)
                .zip(&self.reach)
                .map(|(((&r, &g), &bl), &reach)| {
                    let d = [m[0] - r, m[1] - g, m[2] - bl];
                    let l = (d[0] + d[1] + d[2]) * (1.0 / 3.0);
                    let all = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    // The modifiers move all channels alike: they cannot change the chroma, and the
                    // average channel only so far.
                    let over = (l.abs() - reach).max(0.0);
                    16.0 * ((all - 3.0 * l * l).max(0.0) + 3.0 * over * over)
                }),
        );
    }
}

impl State<'_> {
    /// Tasks of a pass: each plane's rows, [`TASK_ROWS`] at a time.
    fn tasks(&self) -> Vec<(Span, usize, usize)> {
        self.spans
            .iter()
            .flat_map(|&s| {
                (0..s.ny)
                    .step_by(TASK_ROWS)
                    .map(move |y| (s, y, (y + TASK_ROWS).min(s.ny)))
            })
            .collect()
    }

    /// Runs `block(span, index in the span, codes this task chose so far)` over every block in
    /// raster order within each task, and gathers the results in order.
    fn pass<T: Send, C>(
        &self,
        start: impl Fn() -> C + Sync,
        block: impl Fn(&mut C, &Span, usize, &[T], usize) -> T + Sync,
    ) -> Vec<T> {
        let parts: Vec<Vec<T>> = self
            .tasks()
            .into_par_iter()
            .map(|(span, y0, y1)| {
                let mut c = start();
                let mut out = Vec::with_capacity((y1 - y0) * span.nx);
                for i in y0 * span.nx..y1 * span.nx {
                    let t = block(&mut c, &span, i, &out, y0 * span.nx);
                    out.push(t);
                }
                out
            })
            .collect();
        parts.into_iter().flatten().collect()
    }

    /// Each block's endpoint, by [`Shares`] and its neighbors, any selectors allowed.
    fn assign_endpoints(&mut self) {
        let shares = Shares::new(usage(self.endpoints.len(), &self.e), ENDPOINT_ENTRY);
        let bounds = Bounds::new(&self.endpoints);
        let lambda = self.lambda;
        let this = &*self;
        let new: Vec<u16> = this.pass(Vec::new, |lower: &mut Vec<f32>, span, i, out: &[u16], from| {
            let b = &this.src[span.first + i];
            let now = this.e[span.first + i] as usize;
            let mut best = (FAR, now);
            for j in [i.checked_sub(1).filter(|_| i % span.nx > 0), i.checked_sub(span.nx)] {
                let Some(j) = j else { continue };
                let c = if j >= from {
                    out[j - from]
                } else {
                    this.e[span.first + j]
                } as usize;
                let j = least(&table(b, this.endpoints[c])) as f32 * b.w + lambda * NEIGHBOR;
                if j < best.0 {
                    best = (j, c);
                }
            }
            if best.0 <= b.least as f32 * b.w + lambda * (NEIGHBOR + 0.5) {
                return best.1 as u16;
            }
            bounds.fill(b, lower);
            let cost = |c: usize| lambda * (2.0 + shares.bits(now, c));
            let mut look = |c: usize| {
                let j = least(&table(b, this.endpoints[c])) as f32 * b.w + cost(c);
                if j < best.0 {
                    best = (j, c);
                }
            };
            look(now);
            let near = (0..lower.len()).min_by(|&x, &y| lower[x].total_cmp(&lower[y]));
            if let Some(c) = near.filter(|&c| c != now) {
                look(c);
            }
            for c in 0..lower.len() {
                let low = lower[c] * b.w;
                if low < best.0 && low + cost(c) < best.0 {
                    let j = least(&table(b, this.endpoints[c])) as f32 * b.w + cost(c);
                    if j < best.0 {
                        best = (j, c);
                    }
                }
            }
            best.1 as u16
        });
        self.e = new;
        compact(&mut self.endpoints, &mut self.e);
    }

    /// Moves each endpoint to the best value for its blocks, with the selectors `of` gives them.
    fn move_endpoints(&mut self, of: impl Fn(usize) -> Selectors + Sync) {
        /// Per selector: the weight of its texels, and their weighted channel sums.
        #[derive(Clone, Copy, Default)]
        struct Sums {
            n: [f64; 4],
            v: [[f64; 3]; 4],
        }
        let picks: Vec<Selectors> = (0..self.src.len()).into_par_iter().map(&of).collect();
        let mut sums = vec![Sums::default(); self.endpoints.len()];
        for ((b, &c), s) in self.src.iter().zip(&self.e).zip(picks) {
            let t = &mut sums[c as usize];
            for i in 0..16 {
                let k = s.get(i);
                t.n[k] += b.w as f64;
                for ch in 0..3 {
                    t.v[k][ch] += (b.w * b.v[ch][i] as f32) as f64;
                }
            }
        }
        self.endpoints.par_iter_mut().zip(&sums).for_each(|(e, t)| {
            // The blocks' error, less a constant, splits by channel.
            let channel = |m: &[i32; 4], ch: usize, v: u8| -> f64 {
                let base = (v as i32) << 3 | (v as i32) >> 2;
                (0..4)
                    .map(|k| {
                        let x = (base + m[k]).clamp(0, 255) as f64;
                        t.n[k] * x * x - 2.0 * x * t.v[k][ch]
                    })
                    .sum()
            };
            let error = |e: &Endpoint| -> f64 {
                let m = steps(e.inten as usize);
                (0..3).map(|ch| channel(&m, ch, e.rgb[ch])).sum()
            };
            let mut best = (error(e), *e);
            for inten in 0..8u8 {
                let m = steps(inten as usize);
                let mut err = 0.0;
                let rgb = std::array::from_fn(|ch| {
                    let (x, v) = (0..32u8)
                        .map(|v| (channel(&m, ch, v), v))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap_or((0.0, 0));
                    err += x;
                    v
                });
                // Only a real gain moves a code: ties would wander.
                if err < best.0 - 1e-6 * best.0.abs() {
                    best = (err, Endpoint { rgb, inten });
                }
            }
            *e = best.1;
        });
        merge(&mut self.endpoints, &mut self.e);
    }

    /// Each block's selectors for its endpoint, by [`Shares`].
    fn assign_selectors(&mut self) {
        let shares = Shares::new(usage(self.selectors.len(), &self.s), SELECTOR_ENTRY);
        // Cheapest first, so a search can stop once the bits alone cost too much.
        let mut cheap: Vec<u16> = (0..self.selectors.len() as u16).collect();
        cheap.sort_by(|&a, &b| shares.joined[a as usize].total_cmp(&shares.joined[b as usize]));
        let codes: Vec<Selectors> = cheap.iter().map(|&c| self.selectors[c as usize]).collect();
        let lambda = self.lambda;
        let new: Vec<u16> = (0..self.src.len())
            .into_par_iter()
            .map(|i| {
                let b = &self.src[i];
                let t = table(b, self.endpoints[self.e[i] as usize]);
                let floor = least(&t) as f32 * b.w;
                let r = rows(&t);
                let now = self.s[i] as usize;
                let own = row_error(&r, self.selectors[now]) as f32 * b.w + lambda * shares.own[now];
                let mut best = (own, now);
                for (&c, &s) in cheap.iter().zip(&codes) {
                    let c = c as usize;
                    if floor + lambda * shares.joined[c] >= best.0 {
                        break;
                    }
                    let j = row_error(&r, s) as f32 * b.w + lambda * shares.bits(now, c);
                    if j < best.0 {
                        best = (j, c);
                    }
                }
                best.1 as u16
            })
            .collect();
        self.s = new;
        compact(&mut self.selectors, &mut self.s);
    }

    /// Moves each selector pattern to the best for its blocks and their endpoints.
    fn move_selectors(&mut self) {
        let tables: Vec<Table> = (self.src.par_iter().zip(&self.e))
            .map(|(b, &e)| table(b, self.endpoints[e as usize]))
            .collect();
        let mut sums = vec![[[0f64; 16]; 4]; self.selectors.len()];
        for ((b, t), &s) in self.src.iter().zip(&tables).zip(&self.s) {
            for (sum, t) in sums[s as usize].iter_mut().zip(t) {
                for (x, &e) in sum.iter_mut().zip(t) {
                    *x += (b.w * e as f32) as f64;
                }
            }
        }
        self.selectors.par_iter_mut().zip(&sums).for_each(|(s, t)| {
            let mut v = 0u32;
            for i in 0..16 {
                // The selector it has, unless another is better.
                let mut k = s.get(i);
                for j in 0..4 {
                    if t[j][i] < t[k][i] {
                        k = j;
                    }
                }
                v |= (k as u32) << (2 * i);
            }
            *s = Selectors(v);
        });
        merge(&mut self.selectors, &mut self.s);
    }

    fn slices(&self) -> Vec<Slice> {
        self.spans
            .iter()
            .map(|s| {
                let r = s.first..s.first + s.nx * s.ny;
                Slice {
                    nx: s.nx,
                    ny: s.ny,
                    endpoints: self.e[r.clone()].to_vec(),
                    selectors: self.s[r].to_vec(),
                }
            })
            .collect()
    }

    /// Orders the endpoint codebook as the coder will, so that index differences mean something.
    fn sort_endpoints(&mut self) {
        let o = order(&self.endpoints, &self.slices());
        let mut place = vec![0u16; o.len()];
        for (k, &c) in o.iter().enumerate() {
            place[c as usize] = k as u16;
        }
        self.endpoints = o.iter().map(|&c| self.endpoints[c as usize]).collect();
        for e in &mut self.e {
            *e = place[*e as usize];
        }
    }

    /// Each block's endpoint and selectors together, by the coder's measured costs.
    fn assign_both(&mut self, tries: usize) {
        self.sort_endpoints();
        let rates = Rates::measure(&self.slices(), self.endpoints.len(), self.selectors.len());
        // A code's entry goes when its last block leaves.
        let entry = |n: Vec<u32>, bits: f32| -> Vec<f32> { n.iter().map(|&c| bits / c.max(1) as f32).collect() };
        let entry_e = entry(usage(self.endpoints.len(), &self.e), ENDPOINT_ENTRY);
        let entry_s = entry(usage(self.selectors.len(), &self.s), SELECTOR_ENTRY);
        let full: Vec<f32> = rates.selector.iter().zip(&entry_s).map(|(a, b)| a + b).collect();
        let mut cheap: Vec<u16> = (0..self.selectors.len() as u16).collect();
        cheap.sort_by(|&a, &b| full[a as usize].total_cmp(&full[b as usize]));
        let codes: Vec<(f32, Selectors)> = cheap
            .iter()
            .map(|&c| (full[c as usize], self.selectors[c as usize]))
            .collect();
        let least_place = rates.place.iter().copied().fold(FAR, f32::min);
        let least_bits = codes.first().map_or(0.0, |c| c.0).min(least_place);
        let bounds = Bounds::new(&self.endpoints);
        let lambda = self.lambda;
        let n = self.endpoints.len();
        let this = &*self;
        struct Work {
            lower: Vec<f32>,
            /// (score with free selectors, bits, code)
            list: Vec<(f32, f32, usize)>,
            history: History,
        }
        let start = || Work {
            lower: Vec::new(),
            list: Vec::new(),
            history: History::new(),
        };
        let new: Vec<(u16, u16)> = this.pass(start, |w, span, i, out: &[(u16, u16)], from| {
            let at = span.first + i;
            let b = &this.src[at];
            let e_of = |j: usize| -> usize {
                if j >= from {
                    out[j - from].0 as usize
                } else {
                    this.e[span.first + j] as usize
                }
            };
            let (x, y) = (i % span.nx, i / span.nx);
            let prev = if i > 0 { e_of(i - 1) } else { 0 };
            let free = |c: usize, bits: f32| {
                let e = least(&table(b, this.endpoints[c]));
                (e as f32 * b.w + lambda * bits, bits, c)
            };
            let sent = |c: usize| {
                let d = if c >= prev { c - prev } else { c + n - prev };
                rates.way[DELTA as usize] + rates.delta[d] + entry_e[c]
            };
            w.list.clear();
            for (way, j) in [
                (LEFT, (x > 0).then(|| i - 1)),
                (UP, (y > 0).then(|| i - span.nx)),
                (UP_LEFT, (x > 0 && y > 0).then(|| i - span.nx - 1)),
            ] {
                if let Some(j) = j {
                    let c = e_of(j);
                    if w.list.iter().all(|l| l.2 != c) {
                        w.list.push(free(c, rates.way[way as usize]));
                    }
                }
            }
            let near = w.list.len();
            let now = this.e[at] as usize;
            if w.list.iter().all(|l| l.2 != now) {
                w.list.push(free(now, sent(now)));
            }
            // The others worth a look: `tries` of them with the lowest scores.
            let sure = b.least as f32 * b.w + lambda * rates.way.iter().copied().fold(FAR, f32::min);
            if w.list.iter().all(|l| l.0 > sure + lambda) {
                bounds.fill(b, &mut w.lower);
                for c in 0..n {
                    let low = w.lower[c] * b.w;
                    let worst = if w.list.len() < near + tries + 1 {
                        FAR
                    } else {
                        w.list[near..].iter().fold(0f32, |m, l| m.max(l.0))
                    };
                    if low >= worst || w.list.iter().any(|l| l.2 == c) {
                        continue;
                    }
                    let bits = sent(c);
                    if low + lambda * bits >= worst {
                        continue;
                    }
                    let l = free(c, bits);
                    if w.list.len() < near + tries + 1 {
                        w.list.push(l);
                    } else if l.0 < worst
                        && let Some(k) = (near..w.list.len()).max_by(|&a, &b| w.list[a].0.total_cmp(&w.list[b].0))
                    {
                        w.list[k] = l;
                    }
                }
            }
            w.list.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut best = (FAR, now, this.s[at]);
            for &(score, bits, c) in &w.list {
                if score + lambda * least_bits >= best.0 {
                    break;
                }
                let t = table(b, this.endpoints[c]);
                let e_cost = lambda * bits;
                let r = rows(&t);
                for k in 0..super::codec::HISTORY {
                    let s = w.history.get(k);
                    let Some(&code) = this.selectors.get(s as usize) else {
                        continue;
                    };
                    let j = row_error(&r, code) as f32 * b.w + e_cost + lambda * rates.place[k];
                    if j < best.0 {
                        best = (j, c, s);
                    }
                }
                for (&k, &(bits, code)) in cheap.iter().zip(&codes) {
                    if score + lambda * bits >= best.0 {
                        break;
                    }
                    let j = row_error(&r, code) as f32 * b.w + e_cost + lambda * bits;
                    if j < best.0 {
                        best = (j, c, k);
                    }
                }
            }
            // As the coder will: an index in the history is always sent as its place.
            match w.history.find(best.2) {
                Some(k) => w.history.touch(k),
                None => w.history.add(best.2),
            }
            (best.1 as u16, best.2)
        });
        (self.e, self.s) = new.into_iter().unzip();
        compact(&mut self.endpoints, &mut self.e);
        compact(&mut self.selectors, &mut self.s);
    }
}

/// The values of `all` with the greatest total weight, at most [`MAX_CODES`], and each item's index
/// among them; items left out get one of them for now.
fn heaviest<T: Copy + Ord + std::hash::Hash>(all: &[T], weight: impl Fn(usize) -> f32) -> (Vec<T>, Vec<u16>) {
    let mut n: HashMap<T, f64> = HashMap::new();
    for (i, &x) in all.iter().enumerate() {
        *n.entry(x).or_default() += weight(i) as f64;
    }
    let mut codes: Vec<(f64, T)> = n.into_iter().map(|(x, n)| (n, x)).collect();
    codes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    codes.truncate(MAX_CODES);
    let codes: Vec<T> = codes.into_iter().map(|c| c.1).collect();
    let place: HashMap<T, u16> = codes.iter().copied().zip(0..).collect();
    let at = all.iter().map(|x| place.get(x).copied().unwrap_or(0)).collect();
    (codes, at)
}

/// Encodes a texture's levels, largest first, to raw blocks ([`super::block_bytes`]) each. `alpha`
/// says whether to encode alpha; without it every block is opaque.
pub fn encode_levels(levels: &[&Surface], alpha: bool, effort: u8, p: &RdoParams) -> Vec<Vec<u8>> {
    let cfg = cfg(effort);
    let mut src: Vec<Src> = Vec::new();
    let mut spans: Vec<Span> = Vec::new();
    let blocks: Vec<Vec<Block>> = levels.iter().map(|l| l.blocks()).collect();
    for alpha in [false, true].into_iter().take(1 + alpha as usize) {
        for (l, b) in levels.iter().zip(&blocks) {
            let nx = l.blocks_x() as usize;
            spans.push(Span {
                first: src.len(),
                nx,
                ny: b.len() / nx.max(1),
            });
            src.extend(sources(b, nx, alpha, effort >= 5, p));
        }
    }
    let own: Vec<Endpoint> = src.iter().map(|b| b.own).collect();
    let (endpoints, e) = heaviest(&own, |_| 1.0);
    let mut st = State {
        src: &src,
        spans: &spans,
        lambda: p.lambda.max(0.0),
        endpoints,
        selectors: Vec::new(),
        e,
        s: Vec::new(),
    };
    let free = |st: &State, i: usize| best_selectors(&table(&st.src[i], st.endpoints[st.e[i] as usize]));
    for _ in 0..cfg.endpoint_passes {
        st.assign_endpoints();
        let picks: Vec<Selectors> = (0..src.len()).into_par_iter().map(|i| free(&st, i)).collect();
        st.move_endpoints(|i| picks[i]);
    }
    let picks: Vec<Selectors> = (0..src.len()).into_par_iter().map(|i| free(&st, i)).collect();
    // A pattern's weight: how far apart the colors are that a wrong one would mix up.
    (st.selectors, st.s) = heaviest(&picks, |i| {
        let reach = steps(st.endpoints[st.e[i] as usize].inten as usize)[3] as f32;
        src[i].w * reach * reach
    });
    for _ in 0..cfg.selector_passes {
        st.assign_selectors();
        st.move_selectors();
    }
    for _ in 0..cfg.joint_passes {
        st.assign_both(cfg.tries);
        let picks: Vec<Selectors> = st.s.iter().map(|&s| st.selectors[s as usize]).collect();
        st.move_endpoints(|i| picks[i]);
        st.move_selectors();
    }

    let code = |i: usize| (st.endpoints[st.e[i] as usize], st.selectors[st.s[i] as usize]);
    (0..levels.len())
        .map(|l| {
            let n = blocks[l].len();
            let mut out = Vec::with_capacity(n * 16);
            for i in 0..n {
                let a = if alpha {
                    code(spans[levels.len() + l].first + i)
                } else {
                    OPAQUE
                };
                out.extend_from_slice(&block_bytes(code(spans[l].first + i), a));
            }
            out
        })
        .collect()
}

/// Encodes one block on its own to its 16 bytes, as well as ETC1S can.
pub fn encode_block(px: &Block) -> [u8; 16] {
    let p = RdoParams::with_lambda(0.0);
    let one = |alpha: bool| {
        let b = &sources(std::slice::from_ref(px), 0, alpha, true, &p)[0];
        (b.own, best_selectors(&table(b, b.own)))
    };
    let opaque = px.iter().all(|t| t[3] == 255);
    block_bytes(one(false), if opaque { OPAQUE } else { one(true) })
}
