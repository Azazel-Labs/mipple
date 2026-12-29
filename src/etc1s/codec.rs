//! The lossless half of ETC1S: BasisLZ, which stores blocks as indices into two codebooks.
//!
//! [`pack`] turns blocks whose endpoints and selectors already come from small enough codebooks
//! into BasisLZ's compressed codebooks, Huffman tables and slices, and [`unpack`] reverses it.
//! Written from the public-domain ".basis File Format and ETC1S Texture Video Specification".
//!
//! Endpoint indices are predicted from the blocks to the left, above and above left, or sent as
//! the difference from the previous block's, so the order of the endpoint codebook matters
//! ([`endpoint_order`]). Selector indices are sent as they are, or as a place in a list of recent
//! ones ([`History`]).

use super::bits::{BitReader, BitWriter, Decoder, Huffman, vlc_bits};
use super::{Endpoint, Plane, Selectors};
use std::collections::HashMap;

/// Most entries mipple puts in a codebook. The selector symbols, which add [`HISTORY`] places and
/// a run symbol, must fit a Huffman table; the reference encoder has the same limit.
pub const MAX_CODES: usize = 16128;
/// Places in the selector history.
pub const HISTORY: usize = 64;

/// Endpoint prediction symbols: two bits for each block of a 2x2 group, and a run.
const PREDS: usize = 256 + 1;
const PRED_RUN: usize = 256;
const PRED_RUN_MIN: u32 = 3;
const PRED_RUN_CHUNK: u32 = 4;
/// Selector runs: this many repeats of history place 0 or more, in a symbol of [`RUNS`].
const RUN_MIN: u32 = 3;
const RUNS: usize = 64;
const RUN_CHUNK: u32 = 7;

/// How a block's endpoint index is given.
pub(super) const LEFT: u8 = 0;
pub(super) const UP: u8 = 1;
pub(super) const UP_LEFT: u8 = 2;
pub(super) const DELTA: u8 = 3;

/// One slice: a plane (color or alpha) of one mip level, as codebook indices in raster order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Slice {
    /// Blocks across and down.
    pub nx: usize,
    pub ny: usize,
    pub endpoints: Vec<u16>,
    pub selectors: Vec<u16>,
}

/// BasisLZ data, in the pieces KTX2 stores.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Packed {
    pub endpoint_count: usize,
    pub selector_count: usize,
    pub endpoints: Vec<u8>,
    pub selectors: Vec<u8>,
    pub tables: Vec<u8>,
    pub slices: Vec<Vec<u8>>,
}

impl Packed {
    /// Bytes of everything.
    pub fn len(&self) -> usize {
        self.endpoints.len()
            + self.selectors.len()
            + self.tables.len()
            + self.slices.iter().map(Vec::len).sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The recently used selector indices, roughly most used first ("approximate move to front").
#[derive(Clone)]
pub struct History {
    v: [u16; HISTORY],
    next: usize,
}

impl Default for History {
    fn default() -> Self {
        Self::new()
    }
}

impl History {
    pub fn new() -> Self {
        History {
            v: [0; HISTORY],
            next: HISTORY / 2,
        }
    }

    /// The first place holding `s`.
    #[inline]
    pub fn find(&self, s: u16) -> Option<usize> {
        self.v.iter().position(|&x| x == s)
    }

    #[inline]
    pub fn get(&self, at: usize) -> u16 {
        self.v[at]
    }

    /// Notes a use of place `at`: it moves halfway to the front.
    #[inline]
    pub fn touch(&mut self, at: usize) {
        self.v.swap(at / 2, at);
    }

    /// Notes an index sent in full, and returns its place.
    #[inline]
    pub fn add(&mut self, s: u16) -> usize {
        let at = self.next;
        self.v[at] = s;
        self.next += 1;
        if self.next == HISTORY {
            self.next = HISTORY / 2;
        }
        at
    }
}

/// One step of a slice's bit stream.
#[derive(Clone, Copy)]
enum Token {
    Pred(u16),
    Delta(u16),
    Selector(u16),
    Run(u16),
    /// A value in chunks of this many bits.
    Vlc(u32, u32),
}

/// Symbol counts, or codes, of the four tables slices use.
struct Models<T> {
    pred: T,
    delta: T,
    selector: T,
    run: T,
}

/// The ways block `i`'s endpoint index can be given, as a bit mask over [`LEFT`]..=[`DELTA`].
#[inline]
fn ways(s: &Slice, i: usize) -> u8 {
    let (x, y) = (i % s.nx, i / s.nx);
    let e = s.endpoints[i];
    let mut m = 1 << DELTA;
    if x > 0 && s.endpoints[i - 1] == e {
        m |= 1 << LEFT;
    }
    if y > 0 && s.endpoints[i - s.nx] == e {
        m |= 1 << UP;
    }
    if x > 0 && y > 0 && s.endpoints[i - s.nx - 1] == e {
        m |= 1 << UP_LEFT;
    }
    m
}

/// The difference of block `i`'s endpoint index from the previous block's, as it is sent.
#[inline]
fn delta(s: &Slice, i: usize, codes: usize) -> usize {
    let prev = if i > 0 { s.endpoints[i - 1] as usize } else { 0 };
    let e = s.endpoints[i] as usize;
    if e >= prev { e - prev } else { e + codes - prev }
}

/// Picks each 2x2 group's prediction symbol: the cheapest sequence for the slice. `cost` gives a
/// symbol's bits and `delta_cost` an index difference's; a symbol equal to the previous group's is
/// nearly free, since runs are coded.
fn predictions(s: &Slice, codes: usize, cost: impl Fn(usize) -> f32, delta_cost: impl Fn(usize) -> f32) -> Vec<u8> {
    const REPEAT: f32 = 0.25;
    let cost: [f32; 256] = std::array::from_fn(cost);
    // The cheapest way to get to the current group with each symbol, less the cheapest of all.
    let mut reach = [0f32; 256];
    // For each group, that cheapest symbol, and which symbols go on from themselves (a bit each).
    let mut steps: Vec<(u8, [u64; 4])> = Vec::with_capacity(s.nx.div_ceil(2) * s.ny.div_ceil(2));
    for y in (0..s.ny).step_by(2) {
        for x in (0..s.nx).step_by(2) {
            // Blocks past the edge can be given any way.
            let mut masks = [15u8; 4];
            let mut deltas = [0f32; 4];
            for (k, m) in masks.iter_mut().enumerate() {
                let (bx, by) = (x + (k & 1), y + (k >> 1));
                if bx < s.nx && by < s.ny {
                    let i = by * s.nx + bx;
                    *m = ways(s, i);
                    deltas[k] = if *m == 1 << DELTA {
                        0.0
                    } else {
                        delta_cost(delta(s, i, codes))
                    };
                }
            }
            let first = steps.is_empty();
            let mut next = [f32::INFINITY; 256];
            let mut best = (f32::INFINITY, 0u8);
            let mut stay = [0u64; 4];
            for (sym, n) in next.iter_mut().enumerate() {
                let way = |k: usize| (sym >> (2 * k) & 3) as u8;
                if (0..4).any(|k| masks[k] >> way(k) & 1 == 0) {
                    continue;
                }
                *n = cost[sym];
                if !first && reach[sym] + REPEAT < cost[sym] {
                    *n = reach[sym] + REPEAT;
                    stay[sym / 64] |= 1 << (sym % 64);
                }
                for k in 0..4 {
                    if way(k) == DELTA {
                        *n += deltas[k];
                    }
                }
                if *n < best.0 {
                    best = (*n, sym as u8);
                }
            }
            reach = next.map(|c| c - best.0);
            steps.push((best.1, stay));
        }
    }
    let mut out = vec![0u8; steps.len()];
    let mut sym = steps.last().map_or(0, |s| s.0);
    for g in (0..steps.len()).rev() {
        out[g] = sym;
        if g > 0 && steps[g].1[sym as usize / 64] >> (sym % 64) & 1 == 0 {
            sym = steps[g - 1].0;
        }
    }
    out
}

/// A slice's tokens for the given prediction symbols, for a codebook of `codes` endpoints and one
/// of `selectors` selectors.
fn tokens(s: &Slice, codes: usize, selectors: usize, preds: &[u8]) -> Vec<Token> {
    let gx = s.nx.div_ceil(2);
    let mut out = Vec::with_capacity(s.endpoints.len() * 2);
    // Each selector's place in the history, if it has one.
    let mut history = History::new();
    let places: Vec<Option<usize>> = s
        .selectors
        .iter()
        .map(|&x| {
            let at = history.find(x);
            match at {
                Some(0) => {}
                Some(k) => history.touch(k),
                None => {
                    history.add(x);
                }
            }
            at
        })
        .collect();
    // The group and the block the current runs end at.
    let (mut group_end, mut block_end) = (0, 0);
    for i in 0..places.len() {
        let (x, y) = (i % s.nx, i / s.nx);
        let g = y / 2 * gx + x / 2;
        if x % 2 == 0 && y % 2 == 0 && g >= group_end {
            let same = preds[g..].iter().take_while(|&&p| p == preds[g]).count() as u32;
            if g > 0 && preds[g - 1] == preds[g] && same >= PRED_RUN_MIN {
                out.push(Token::Pred(PRED_RUN as u16));
                out.push(Token::Vlc(same - PRED_RUN_MIN, PRED_RUN_CHUNK));
                group_end = g + same as usize;
            } else {
                out.push(Token::Pred(preds[g] as u16));
                group_end = g + 1;
            }
        }
        if preds[g] >> (2 * ((y & 1) * 2 + (x & 1))) & 3 == DELTA {
            out.push(Token::Delta(delta(s, i, codes) as u16));
        }
        if i < block_end {
            continue;
        }
        match places[i] {
            None => out.push(Token::Selector(s.selectors[i])),
            Some(k) => {
                let run = places[i..].iter().take_while(|&&p| p == Some(0)).count() as u32;
                if run < RUN_MIN {
                    out.push(Token::Selector((selectors + k) as u16));
                    continue;
                }
                out.push(Token::Selector((selectors + HISTORY) as u16));
                let n = run - RUN_MIN;
                if n < RUNS as u32 - 1 {
                    out.push(Token::Run(n as u16));
                } else {
                    out.push(Token::Run(RUNS as u16 - 1));
                    out.push(Token::Vlc(n, RUN_CHUNK));
                }
                block_end = i + run as usize;
            }
        }
    }
    out
}

/// The tables for `tokens`.
fn models(tokens: &[Vec<Token>], codes: usize, selectors: usize) -> Models<Huffman> {
    let mut c = Models {
        pred: vec![0u32; PREDS],
        delta: vec![0u32; codes],
        selector: vec![0u32; selectors + HISTORY + 1],
        run: vec![0u32; RUNS],
    };
    for t in tokens.iter().flatten() {
        match *t {
            Token::Pred(s) => c.pred[s as usize] += 1,
            Token::Delta(s) => c.delta[s as usize] += 1,
            Token::Selector(s) => c.selector[s as usize] += 1,
            Token::Run(s) => c.run[s as usize] += 1,
            Token::Vlc(..) => {}
        }
    }
    Models {
        pred: Huffman::from_counts(&c.pred),
        delta: Huffman::from_counts(&c.delta),
        selector: Huffman::from_counts(&c.selector),
        run: Huffman::from_counts(&c.run),
    }
}

/// Which of the three color tables codes a channel after one of value `prev`.
#[inline]
fn color_table(prev: u8) -> usize {
    (prev > 9) as usize + (prev > 21) as usize
}

fn write_endpoints(codes: &[Endpoint]) -> Vec<u8> {
    let gray = codes.iter().all(|e| e.rgb[0] == e.rgb[1] && e.rgb[1] == e.rgb[2]);
    let channels = if gray { 1 } else { 3 };
    // (table, symbol), the fourth table being the intensities'.
    let mut syms = Vec::with_capacity(codes.len() * 4);
    let mut prev = Endpoint { rgb: [16; 3], inten: 0 };
    for e in codes {
        syms.push((3, (e.inten.wrapping_sub(prev.inten) & 7) as usize));
        for c in 0..channels {
            syms.push((
                color_table(prev.rgb[c]),
                (e.rgb[c].wrapping_sub(prev.rgb[c]) & 31) as usize,
            ));
        }
        prev = *e;
    }
    let mut counts = [vec![0u32; 32], vec![0u32; 32], vec![0u32; 32], vec![0u32; 8]];
    for &(t, s) in &syms {
        counts[t][s] += 1;
    }
    let tables = counts.map(|c| Huffman::from_counts(&c));
    let mut w = BitWriter::default();
    for t in &tables {
        t.write(&mut w);
    }
    w.put(gray as u32, 1);
    for (t, s) in syms {
        tables[t].put(&mut w, s);
    }
    w.finish()
}

fn read_endpoints(data: &[u8], n: usize) -> Option<Vec<Endpoint>> {
    let mut r = BitReader::new(data);
    let colors = [Decoder::read(&mut r)?, Decoder::read(&mut r)?, Decoder::read(&mut r)?];
    let inten = Decoder::read(&mut r)?;
    let gray = r.get(1)? != 0;
    let mut prev = Endpoint { rgb: [16; 3], inten: 0 };
    (0..n)
        .map(|_| {
            prev.inten = (prev.inten + (inten.get(&mut r)? & 7) as u8) & 7;
            for c in 0..if gray { 1 } else { 3 } {
                let d = colors[color_table(prev.rgb[c])].get(&mut r)?;
                prev.rgb[c] = (prev.rgb[c] + (d & 31) as u8) & 31;
            }
            if gray {
                prev.rgb = [prev.rgb[0]; 3];
            }
            Some(prev)
        })
        .collect()
}

fn write_selectors(codes: &[Selectors]) -> Vec<u8> {
    let bytes = |s: &Selectors| s.0.to_le_bytes();
    let mut counts = vec![0u32; 256];
    for p in codes.windows(2) {
        for (a, b) in bytes(&p[0]).iter().zip(bytes(&p[1])) {
            counts[(a ^ b) as usize] += 1;
        }
    }
    let table = Huffman::from_counts(&counts);
    // Neither a global nor a hybrid codebook, and not raw.
    let mut w = BitWriter::default();
    w.put(0, 3);
    table.write(&mut w);
    let mut prev = [0u8; 4];
    for (i, s) in codes.iter().enumerate() {
        for (p, b) in prev.iter_mut().zip(bytes(s)) {
            if i == 0 {
                w.put(b as u32, 8);
            } else {
                table.put(&mut w, (*p ^ b) as usize);
            }
            *p = b;
        }
    }
    let coded = w.finish();
    if coded.len() <= codes.len() * 4 {
        return coded;
    }
    let mut w = BitWriter::default();
    w.put(4, 3);
    for b in codes.iter().flat_map(bytes) {
        w.put(b as u32, 8);
    }
    w.finish()
}

fn read_selectors(data: &[u8], n: usize) -> Option<Vec<Selectors>> {
    let mut r = BitReader::new(data);
    let (global, raw) = (r.get(2)?, r.get(1)? != 0);
    if global != 0 {
        return None;
    }
    let table = if raw { None } else { Some(Decoder::read(&mut r)?) };
    let mut prev = [0u8; 4];
    (0..n)
        .map(|i| {
            for p in &mut prev {
                *p = match &table {
                    Some(t) if i > 0 => *p ^ t.get(&mut r)? as u8,
                    _ => r.get(8)? as u8,
                };
            }
            Some(Selectors(u32::from_le_bytes(prev)))
        })
        .collect()
}

/// Bits to code symbols this frequent, by their entropy.
fn entropy(counts: &[u32]) -> f64 {
    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| c as f64 * (total / c as f64).log2())
        .sum()
}

/// Puts the endpoints in an order that makes index differences and the codebook itself cheap:
/// the order for the codebook, as indices into `codes`. `slices` holds indices into `codes`.
fn endpoint_order(codes: &[Endpoint], slices: &[Slice]) -> Vec<u16> {
    let n = codes.len();
    // How often each pair of endpoints follows each other where no prediction will do.
    let mut pairs: HashMap<(u16, u16), u32> = HashMap::new();
    let mut steps: Vec<(u16, u16)> = Vec::new();
    for s in slices {
        for i in 0..s.endpoints.len() {
            if ways(s, i) == 1 << DELTA {
                let (a, b) = (if i > 0 { s.endpoints[i - 1] } else { 0 }, s.endpoints[i]);
                steps.push((a, b));
                if a != b {
                    *pairs.entry((a.min(b), a.max(b))).or_default() += 1;
                }
            }
        }
    }
    let score = |order: &[u16]| -> f64 {
        let mut at = vec![0usize; n];
        for (k, &c) in order.iter().enumerate() {
            at[c as usize] = k;
        }
        let mut counts = vec![0u32; n];
        for &(a, b) in &steps {
            let (a, b) = (at[a as usize], at[b as usize]);
            counts[if b >= a { b - a } else { b + n - a }] += 1;
        }
        let sorted: Vec<Endpoint> = order.iter().map(|&c| codes[c as usize]).collect();
        // Each difference in use also takes a few bits of its table.
        let used = counts.iter().filter(|&&c| c > 0).count();
        entropy(&counts) + 3.0 * used as f64 + 8.0 * write_endpoints(&sorted).len() as f64
    };
    // Dark to bright...
    let mut by_luma: Vec<u16> = (0..n as u16).collect();
    by_luma.sort_by_key(|&c| {
        let e = &codes[c as usize];
        let [r, g, b] = e.rgb.map(|v| v as u32);
        (r * 2 + g * 5 + b, e.inten, g, r, b)
    });
    // ... or neighbors in the image next to each other: starting from the endpoint with the most
    // of them, the one most often beside those placed goes on whichever end is nearer to them.
    let mut near: Vec<Vec<(u16, u32)>> = vec![Vec::new(); n];
    for (&(a, b), &c) in &pairs {
        near[a as usize].push((b, c));
        near[b as usize].push((a, c));
    }
    let mut pull = vec![0u32; n];
    let mut placed = vec![false; n];
    let mut at = vec![0i64; n];
    let mut line = std::collections::VecDeque::with_capacity(n);
    let (mut lo, mut hi) = (0i64, 0i64);
    let mut fallback = by_luma.iter().copied();
    while line.len() < n {
        let next = if line.is_empty() {
            (0..n).max_by_key(|&i| (near[i].iter().map(|x| x.1 as u64).sum::<u64>(), std::cmp::Reverse(i)))
        } else {
            (0..n)
                .filter(|&i| !placed[i])
                .max_by_key(|&i| (pull[i], std::cmp::Reverse(i)))
        };
        // Endpoints beside none of those placed go in by brightness.
        let next = match next {
            Some(i) if pull[i] > 0 || line.is_empty() => i,
            _ => match fallback.find(|&c| !placed[c as usize]) {
                Some(c) => c as usize,
                None => break,
            },
        };
        let side: i64 = near[next]
            .iter()
            .filter(|x| placed[x.0 as usize])
            .map(|&(j, c)| c as i64 * (lo + hi - 2 * at[j as usize]))
            .sum();
        if line.is_empty() {
            line.push_back(next as u16);
        } else if side > 0 {
            lo -= 1;
            at[next] = lo;
            line.push_front(next as u16);
        } else {
            hi += 1;
            at[next] = hi;
            line.push_back(next as u16);
        }
        placed[next] = true;
        for &(j, c) in &near[next] {
            pull[j as usize] += c;
        }
    }
    let line: Vec<u16> = line.into();
    if score(&line) < score(&by_luma) { line } else { by_luma }
}

/// Orders the selector codebook so that each entry shares bytes with the one before.
fn selector_order(codes: &mut [Selectors]) {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx2(codes: &mut [Selectors]) {
        chain(codes);
    }
    codes.sort_unstable();
    match crate::simd::level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` returns Avx2 only when the CPU reports AVX2 and FMA.
        crate::simd::Level::Avx2 => unsafe { avx2(codes) },
        _ => chain(codes),
    }
}

/// Brings the entry most like each one next to it, in sorted `codes`.
#[inline(always)]
fn chain(codes: &mut [Selectors]) {
    // Entries looked through for the next one, and how many at a time.
    const REACH: usize = 2048;
    const GROUP: usize = 32;
    // One bit apart: no two entries are nearer.
    const LEAST: u32 = 9;
    for i in 1..codes.len() {
        let prev = codes[i - 1].0;
        let end = codes.len().min(i + REACH);
        let cost = |s: Selectors| {
            // The bits in each byte, and 8 more for each byte with any.
            let d = s.0 ^ prev;
            let some = (((d & 0x7F7F_7F7F) + 0x7F7F_7F7F) | d) & 0x8080_8080;
            d.count_ones() + 8 * some.count_ones()
        };
        let mut best = (u32::MAX, i);
        for (g, group) in codes[i..end].chunks(GROUP).enumerate() {
            let least = group.iter().fold(u32::MAX, |m, &s| m.min(cost(s)));
            if least < best.0
                && let Some(k) = group.iter().position(|&s| cost(s) == least)
            {
                best = (least, i + g * GROUP + k);
                if least <= LEAST {
                    break;
                }
            }
        }
        // Keeps the rest sorted.
        codes[i..=best.1].rotate_right(1);
    }
}

/// Compresses planes without loss. `None` if they hold more than [`MAX_CODES`] different endpoints
/// or selectors, or no blocks.
pub fn pack(planes: &[Plane]) -> Option<Packed> {
    let mut endpoints: Vec<Endpoint> = planes.iter().flat_map(|p| p.blocks.iter().map(|b| b.0)).collect();
    let mut selectors: Vec<Selectors> = planes.iter().flat_map(|p| p.blocks.iter().map(|b| b.1)).collect();
    endpoints.sort_unstable();
    endpoints.dedup();
    selectors.sort_unstable();
    selectors.dedup();
    if endpoints.is_empty() || endpoints.len() > MAX_CODES || selectors.len() > MAX_CODES {
        return None;
    }
    selector_order(&mut selectors);
    let index = |codes: &[Endpoint]| -> HashMap<Endpoint, u16> { codes.iter().copied().zip(0..).collect() };
    let of_selector: HashMap<Selectors, u16> = selectors.iter().copied().zip(0..).collect();
    let of_endpoint = index(&endpoints);
    let mut slices: Vec<Slice> = planes
        .iter()
        .map(|p| Slice {
            nx: p.nx,
            ny: p.ny,
            endpoints: p.blocks.iter().map(|b| of_endpoint[&b.0]).collect(),
            selectors: p.blocks.iter().map(|b| of_selector[&b.1]).collect(),
        })
        .collect();
    let order = endpoint_order(&endpoints, &slices);
    let mut place = vec![0u16; order.len()];
    for (k, &c) in order.iter().enumerate() {
        place[c as usize] = k as u16;
    }
    for s in &mut slices {
        for e in &mut s.endpoints {
            *e = place[*e as usize];
        }
    }
    let endpoints: Vec<Endpoint> = order.iter().map(|&c| endpoints[c as usize]).collect();
    let (codes, sels) = (endpoints.len(), selectors.len());

    // Prediction symbols by a guess at their cost, then by the codes that gave.
    let tokenize = |pred: &(dyn Fn(usize) -> f32 + Sync), delta: &(dyn Fn(usize) -> f32 + Sync)| -> Vec<Vec<Token>> {
        slices
            .iter()
            .map(|s| tokens(s, codes, sels, &predictions(s, codes, pred, delta)))
            .collect()
    };
    let mut toks = tokenize(&|_| 5.0, &|_| 8.0);
    let mut tables = models(&toks, codes, sels);
    for _ in 0..2 {
        toks = tokenize(&|s| tables.pred.bits(s) as f32, &|d| tables.delta.bits(d) as f32);
        tables = models(&toks, codes, sels);
    }

    let mut w = BitWriter::default();
    for t in [&tables.pred, &tables.delta, &tables.selector, &tables.run] {
        t.write(&mut w);
    }
    w.put(HISTORY as u32, 13);
    let slices = toks
        .iter()
        .map(|toks| {
            let mut w = BitWriter::default();
            for t in toks {
                match *t {
                    Token::Pred(s) => tables.pred.put(&mut w, s as usize),
                    Token::Delta(s) => tables.delta.put(&mut w, s as usize),
                    Token::Selector(s) => tables.selector.put(&mut w, s as usize),
                    Token::Run(s) => tables.run.put(&mut w, s as usize),
                    Token::Vlc(v, chunk) => w.put_vlc(v, chunk),
                }
            }
            w.finish()
        })
        .collect();
    Some(Packed {
        endpoint_count: codes,
        selector_count: sels,
        endpoints: write_endpoints(&endpoints),
        selectors: write_selectors(&selectors),
        tables: w.finish(),
        slices,
    })
}

/// Decompresses planes of `dims` blocks (across, down) each. `None` if the data is malformed.
pub fn unpack(p: &Packed, dims: &[(usize, usize)]) -> Option<Vec<Plane>> {
    if p.slices.len() != dims.len() || p.endpoint_count == 0 || p.selector_count == 0 {
        return None;
    }
    let endpoints = read_endpoints(&p.endpoints, p.endpoint_count)?;
    let selectors = read_selectors(&p.selectors, p.selector_count)?;
    let mut r = BitReader::new(&p.tables);
    let tables = Models {
        pred: Decoder::read(&mut r)?,
        delta: Decoder::read(&mut r)?,
        selector: Decoder::read(&mut r)?,
        run: Decoder::read(&mut r)?,
    };
    let history = r.get(13)? as usize;
    if history != HISTORY {
        // The format allows other sizes, but every known encoder writes this one.
        return None;
    }
    p.slices
        .iter()
        .zip(dims)
        .map(|(data, &(nx, ny))| {
            let s = read_slice(data, nx, ny, &tables, endpoints.len(), selectors.len())?;
            Some(Plane {
                nx,
                ny,
                blocks: s
                    .endpoints
                    .iter()
                    .zip(&s.selectors)
                    .map(|(&e, &x)| (endpoints[e as usize], selectors[x as usize]))
                    .collect(),
            })
        })
        .collect()
}

fn read_slice(
    data: &[u8],
    nx: usize,
    ny: usize,
    tables: &Models<Decoder>,
    codes: usize,
    selectors: usize,
) -> Option<Slice> {
    let mut r = BitReader::new(data);
    let mut s = Slice {
        nx,
        ny,
        ..Slice::default()
    };
    // A block takes no bits inside runs, so the header's size is not vouched for by the data: grow
    // as blocks are read.
    let mut history = History::new();
    let (mut sym, mut pred_run, mut zeros) = (0usize, 0u32, 0u32);
    let mut preds: Vec<u8> = vec![0; nx.div_ceil(2)];
    for i in 0..nx.checked_mul(ny)? {
        let (x, y) = (i % nx, i / nx);
        if x % 2 == 0 && y % 2 == 0 {
            if pred_run > 0 {
                pred_run -= 1;
            } else {
                let v = tables.pred.get(&mut r)?;
                if v == PRED_RUN {
                    pred_run = r.get_vlc(PRED_RUN_CHUNK)?.checked_add(PRED_RUN_MIN - 1)?;
                } else {
                    sym = v;
                }
            }
            preds[x / 2] = sym as u8;
        }
        let way = preds[x / 2] >> (2 * ((y & 1) * 2 + (x & 1))) & 3;
        let e = match way {
            LEFT if x > 0 => s.endpoints[i - 1],
            UP if y > 0 => s.endpoints[i - nx],
            UP_LEFT if x > 0 && y > 0 => s.endpoints[i - nx - 1],
            DELTA => {
                let prev = if i > 0 { s.endpoints[i - 1] as usize } else { 0 };
                let e = tables.delta.get(&mut r)? + prev;
                (if e >= codes { e - codes } else { e }) as u16
            }
            _ => return None,
        };
        let v = if zeros > 0 {
            zeros -= 1;
            selectors
        } else {
            let v = tables.selector.get(&mut r)?;
            if v == selectors + HISTORY {
                let n = tables.run.get(&mut r)? as u32;
                let n = if n == RUNS as u32 - 1 { r.get_vlc(RUN_CHUNK)? } else { n };
                zeros = n.checked_add(RUN_MIN - 1)?;
                selectors
            } else {
                v
            }
        };
        let x = if v >= selectors {
            let at = v - selectors;
            if at >= HISTORY {
                return None;
            }
            let x = history.get(at);
            if at > 0 {
                history.touch(at);
            }
            x
        } else {
            history.add(v as u16);
            v as u16
        };
        if e as usize >= codes || x as usize >= selectors {
            return None;
        }
        s.endpoints.push(e);
        s.selectors.push(x);
    }
    Some(s)
}

/// What each choice costs in bits, measured on slices already chosen: the encoder's rate model.
pub(super) struct Rates {
    /// By [`LEFT`]..=[`DELTA`], a block's share of its group's prediction symbol.
    pub way: [f32; 4],
    /// By index difference.
    pub delta: Vec<f32>,
    /// By selector index, sent in full.
    pub selector: Vec<f32>,
    /// By history place; place 0 as part of the runs it mostly comes in.
    pub place: [f32; HISTORY],
}

impl Rates {
    pub fn measure(slices: &[Slice], codes: usize, selectors: usize) -> Self {
        let toks: Vec<Vec<Token>> = slices
            .iter()
            .map(|s| tokens(s, codes, selectors, &predictions(s, codes, |_| 5.0, |_| 8.0)))
            .collect();
        let mut way = [0u32; 4];
        let mut delta_counts = vec![0u32; codes];
        let mut sel = vec![0u32; selectors + HISTORY + 1];
        let (mut pred, mut pred_bits, mut run_bits) = (vec![0u32; PREDS], 0f64, 0f64);
        let mut zeros = 0u32;
        for t in toks.iter().flatten() {
            match *t {
                Token::Pred(s) => pred[s as usize] += 1,
                Token::Delta(d) => delta_counts[d as usize] += 1,
                Token::Selector(s) => sel[s as usize] += 1,
                Token::Run(n) => {
                    // Most runs are short: a few bits for the length.
                    run_bits += 4.0;
                    zeros += RUN_MIN + n as u32;
                }
                Token::Vlc(v, chunk) => {
                    let b = vlc_bits(v, chunk) as f64;
                    if chunk == RUN_CHUNK {
                        run_bits += b;
                        zeros += (v + 1).saturating_sub(RUNS as u32);
                    } else {
                        pred_bits += b;
                    }
                }
            }
        }
        let mut blocks = 0u32;
        for s in slices {
            for i in 0..s.endpoints.len() {
                way[ways(s, i).trailing_zeros() as usize] += 1;
                blocks += 1;
            }
        }
        pred_bits += entropy(&pred);
        // A symbol's bits by its count, unseen ones as if seen half the time.
        let bits = |c: f64, total: f64| (total.max(1.0) / c.max(0.5)).log2() as f32;
        // The symbols' real cost next to what independent ways would take.
        let alone = entropy(&way).max(1.0);
        let scale = (pred_bits / alone).min(1.5) as f32;
        let total = blocks as f64;
        let way = way.map(|c| bits(c as f64, total) * scale);
        // Neighboring differences share the count of a rare one.
        let deltas: f64 = delta_counts.iter().map(|&c| c as f64).sum::<f64>() + codes as f64 * 0.25;
        let delta = (0..codes)
            .map(|d| {
                let c = delta_counts[d] as f64;
                let near = (delta_counts[(d + codes - 1) % codes] + delta_counts[(d + 1) % codes]) as f64;
                bits(c * 0.75 + near * 0.125 + 0.25, deltas)
            })
            .collect();
        let total: f64 = sel.iter().map(|&c| c as f64).sum();
        let selector = sel[..selectors].iter().map(|&c| bits(c as f64, total)).collect();
        let mut place: [f32; HISTORY] = std::array::from_fn(|k| bits(sel[selectors + k] as f64, total));
        // Place 0 alone, or in runs: the average over its uses.
        let (single, runs) = (sel[selectors] as f64, sel[selectors + HISTORY] as f64);
        if zeros > 0 {
            let all = single * place[0] as f64 + runs * bits(runs, total) as f64 + run_bits;
            place[0] = (all / (single + zeros as f64)) as f32;
        }
        Rates {
            way,
            delta,
            selector,
            place,
        }
    }
}

/// [`endpoint_order`], for the encoder.
pub(super) fn order(codes: &[Endpoint], slices: &[Slice]) -> Vec<u16> {
    endpoint_order(codes, slices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(planes: &[Plane]) -> Packed {
        let p = pack(planes).unwrap();
        let dims: Vec<_> = planes.iter().map(|p| (p.nx, p.ny)).collect();
        assert_eq!(unpack(&p, &dims).as_deref(), Some(planes));
        p
    }

    /// A plane of `nx`x`ny` blocks from small codebooks, with stretches that repeat.
    fn plane(nx: usize, ny: usize, codes: u32, gray: bool, seed: &mut u32) -> Plane {
        let mut next = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *seed >> 8
        };
        let mut blocks: Vec<(Endpoint, Selectors)> = Vec::new();
        for i in 0..nx * ny {
            let mut b = match (next() % 8, blocks.last()) {
                (0..=4, Some(&b)) => b,
                (5, Some(&b)) if i >= nx => (blocks[i - nx].0, b.1),
                _ => {
                    let (e, s) = (next() % codes, next() % codes);
                    let rgb = [e % 32, e / 7 % 32, e / 3 % 32].map(|v| v as u8);
                    let e = Endpoint {
                        rgb,
                        inten: (e % 8) as u8,
                    };
                    (e, Selectors(s.wrapping_mul(0x9E37_79B9)))
                }
            };
            if gray {
                b.0.rgb = [b.0.rgb[0]; 3];
            }
            blocks.push(b);
        }
        Plane { nx, ny, blocks }
    }

    #[test]
    fn planes_roundtrip() {
        let mut seed = 1;
        for codes in [1, 2, 50, 3000] {
            for gray in [false, true] {
                let planes: Vec<Plane> = [(64, 48), (32, 24), (17, 5), (1, 9), (9, 1), (1, 1)]
                    .into_iter()
                    .map(|(x, y)| plane(x, y, codes, gray, &mut seed))
                    .collect();
                check(&planes);
            }
        }
    }

    #[test]
    fn flat_planes_are_nearly_free() {
        let p = Plane {
            nx: 256,
            ny: 256,
            blocks: vec![super::super::OPAQUE; 256 * 256],
        };
        let packed = check(&[p]);
        assert!(packed.slices[0].len() < 16, "{}", packed.slices[0].len());
    }

    #[test]
    fn malformed_data_is_none() {
        let mut seed = 7;
        let p = check(&[plane(16, 16, 200, false, &mut seed)]);
        let dims = [(16, 16)];
        let mut q = p.clone();
        let half = q.slices[0].len() / 2;
        q.slices[0].truncate(half);
        assert!(unpack(&q, &dims).is_none());
        // Any byte changed: a different answer or none, but no panic.
        for part in 0..4 {
            let len = [&p.endpoints, &p.selectors, &p.tables, &p.slices[0]][part].len();
            for i in 0..len {
                let mut q = p.clone();
                let data = match part {
                    0 => &mut q.endpoints,
                    1 => &mut q.selectors,
                    2 => &mut q.tables,
                    _ => &mut q.slices[0],
                };
                data[i] ^= 0x55;
                let _ = unpack(&q, &dims);
            }
        }
    }
}
