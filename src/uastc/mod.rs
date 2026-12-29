//! UASTC LDR 4x4: Basis Universal's high-quality universal format, 16 bytes per 4x4 block.
//!
//! A UASTC block is a restricted ASTC 4x4 block whose partitions, weights and endpoint modes all
//! exist in BC7 too, plus hints that make transcoding to ETC1, ETC2 and BC1 cheap. A loader turns
//! it into whatever the GPU samples: ASTC without loss ([`to_astc`]), BC7 nearly so
//! ([`to_bc7`]), and the rest by re-encoding with the hints. In KTX2 it has no `vkFormat`; the
//! data format descriptor names it (see [`crate::ktx2`]).
//!
//! Written from the public-domain UASTC specification (the Basis Universal wiki). The
//! specification leaves how the ETC hints are used to Binomial's transcoder, so [`hints`] models
//! what that transcoder does with them, without sharing its code.
//!
//! * [`Uastc`] is a block's fields; [`Uastc::unpack`] / [`Uastc::pack`] convert to and from bytes.
//! * [`decode`] decodes as ASTC and BC7 hardware does; [`decode_reference`] as the specification
//!   does (it truncates where hardware rounds), which is what a transcoder sees.
//! * [`encode`] picks the mode, partition, endpoints and weights; [`rdo`] trades error for size.

pub mod encode;
pub mod hints;
pub mod rdo;
pub mod tables;

use crate::astc::{BlockMode, Symbolic, WEIGHT_UNQUANT};
use crate::bc7::Bc7Block;
use crate::surface::{Block, Rgba};
use hints::Hints;
use tables::{MODE, MODE_OF, MODES, Mode, Pattern, SOLID, patterns, range};

pub use encode::{encode_block, encode_surface};

/// What an invalid block decodes to.
pub const ERROR: Rgba = [255, 0, 255, 255];

/// A UASTC block's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Uastc {
    /// 0..=18.
    pub mode: u8,
    /// Index into the mode's partition patterns.
    pub pattern: u8,
    /// The channel the second weight plane drives, in dual-plane modes (3 otherwise).
    pub ccs: u8,
    /// Endpoints as ISE codes, in ASTC's order: subset by subset, channel by channel, low then
    /// high.
    pub ep: [u8; 18],
    /// Weights, planes interleaved per texel.
    pub weights: [u8; 32],
    /// The color of a [`SOLID`] block.
    pub solid: Rgba,
    pub hints: Hints,
}

/// Packs fields into 128 bits, lowest bit first.
struct Bits {
    v: u128,
    pos: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, x: u32, n: u32) {
        debug_assert!(x < 1 << n);
        self.v |= (x as u128) << self.pos;
        self.pos += n;
    }

    #[inline(always)]
    fn get(&mut self, n: u32) -> u32 {
        let x = (self.v >> self.pos) as u32 & ((1 << n) - 1);
        self.pos += n;
        x
    }
}

/// (values per trit or quint group, base, bits of a group by its size) of an ISE range's kind.
const fn group(kind: u8) -> (usize, u32, [u8; 6]) {
    match kind {
        1 => (5, 3, [0, 2, 4, 5, 7, 8]),
        2 => (3, 5, [0, 3, 5, 7, 0, 0]),
        _ => (18, 1, [0; 6]),
    }
}

impl Uastc {
    /// A solid block, its ETC1 hints chosen.
    pub fn solid(c: Rgba) -> Self {
        Uastc {
            mode: SOLID,
            pattern: 0,
            ccs: 3,
            ep: [0; 18],
            weights: [0; 32],
            solid: c,
            hints: Hints::solid(c),
        }
    }

    #[inline(always)]
    pub fn info(&self) -> &'static Mode {
        &MODE[self.mode as usize]
    }

    /// The block's partition pattern.
    #[inline(always)]
    pub fn partition(&self) -> &'static Pattern {
        &patterns(self.info().patterns)[self.pattern as usize]
    }

    /// The first bit of the weights: everything below is mode, hints, partition and endpoints.
    pub fn weight_start(mode: u8) -> u32 {
        static T: std::sync::OnceLock<[u8; MODES]> = std::sync::OnceLock::new();
        T.get_or_init(|| {
            std::array::from_fn(|m| {
                let md = &MODE[m];
                let hints = 1 + md.long_hints as usize * 6 + 8 + md.has_alpha() as usize * 8;
                let part = match md.patterns {
                    tables::Patterns::One => 0,
                    tables::Patterns::Three => 4,
                    _ => 5,
                };
                let ends = crate::astc::ise_bits(md.values(), md.color_quant as usize);
                (md.code_len as usize + hints + part + 2 * md.has_ccs() as usize + ends) as u8
            })
        })[mode as usize] as u32
    }

    /// Packs the block. Anchor weights must have their top bit clear ([`Uastc::canonical`]).
    pub fn pack(&self) -> [u8; 16] {
        let md = self.info();
        let mut b = Bits { v: 0, pos: 0 };
        b.put(md.code as u32, md.code_len as u32);
        let h = &self.hints;
        if self.mode == SOLID {
            for c in self.solid {
                b.put(c as u32, 8);
            }
            b.put(h.etc1_diff as u32, 1);
            b.put(h.etc1_inten[0] as u32, 3);
            b.put(h.solid_sel as u32, 2);
            for c in h.solid_rgb {
                b.put(c as u32, 5);
            }
            return b.v.to_le_bytes();
        }
        b.put(h.bc1[0] as u32, 1);
        if md.long_hints {
            b.put(h.bc1[1] as u32, 1);
        }
        b.put(h.etc1_flip as u32, 1);
        b.put(h.etc1_diff as u32, 1);
        b.put(h.etc1_inten[0] as u32, 3);
        b.put(h.etc1_inten[1] as u32, 3);
        if md.long_hints {
            b.put(h.etc1_bias as u32, 5);
        }
        if md.has_alpha() {
            b.put(h.etc2 as u32, 8);
        }
        match md.patterns {
            tables::Patterns::One => {}
            tables::Patterns::Three => b.put(self.pattern as u32, 4),
            _ => b.put(self.pattern as u32, 5),
        }
        if md.has_ccs() {
            b.put(self.ccs as u32, 2);
        }
        let vals = &self.ep[..md.values()];
        let (kind, bits) = md.color_layout();
        let (size, base, code_bits) = group(kind);
        if kind != 0 {
            for g in vals.chunks(size) {
                let code = g.iter().rev().fold(0, |a, &v| a * base + (v as u32 >> bits));
                b.put(code, code_bits[g.len()] as u32);
            }
        }
        for &v in vals {
            b.put(v as u32 & ((1 << bits) - 1), bits as u32);
        }
        debug_assert_eq!(b.pos, Self::weight_start(self.mode));
        let p = self.partition();
        let planes = 1 + md.dual as usize;
        for i in 0..16 {
            let n = md.weight_bits as u32 - p.is_anchor(md.subsets(), i) as u32;
            for &w in &self.weights[i * planes..(i + 1) * planes] {
                b.put(w as u32, n);
            }
        }
        debug_assert!(b.pos <= 128);
        b.v.to_le_bytes()
    }

    /// Reads a block's fields, or `None` for a reserved mode or partition pattern.
    pub fn unpack(raw: &[u8; 16]) -> Option<Self> {
        let mode = MODE_OF[raw[0] as usize & 127];
        let md = MODE.get(mode as usize)?;
        let mut b = Bits {
            v: u128::from_le_bytes(*raw),
            pos: md.code_len as u32,
        };
        let mut u = Uastc {
            mode,
            pattern: 0,
            ccs: 3,
            ep: [0; 18],
            weights: [0; 32],
            solid: [0; 4],
            hints: Hints::default(),
        };
        let h = &mut u.hints;
        if mode == SOLID {
            u.solid = std::array::from_fn(|_| b.get(8) as u8);
            h.etc1_diff = b.get(1) != 0;
            h.etc1_inten[0] = b.get(3) as u8;
            h.solid_sel = b.get(2) as u8;
            h.solid_rgb = std::array::from_fn(|_| b.get(5) as u8);
            return Some(u);
        }
        h.bc1[0] = b.get(1) != 0;
        if md.long_hints {
            h.bc1[1] = b.get(1) != 0;
        }
        h.etc1_flip = b.get(1) != 0;
        h.etc1_diff = b.get(1) != 0;
        h.etc1_inten = std::array::from_fn(|_| b.get(3) as u8);
        if md.long_hints {
            h.etc1_bias = b.get(5) as u8;
        }
        if md.has_alpha() {
            h.etc2 = b.get(8) as u8;
        }
        u.pattern = match md.patterns {
            tables::Patterns::One => 0,
            tables::Patterns::Three => b.get(4) as u8,
            _ => b.get(5) as u8,
        };
        if u.pattern as usize >= patterns(md.patterns).len() {
            return None;
        }
        if md.has_ccs() {
            u.ccs = b.get(2) as u8;
        }
        let n = md.values();
        let (kind, bits) = md.color_layout();
        let (size, base, code_bits) = group(kind);
        let mut high = [0u8; 18];
        if kind != 0 {
            for g in high[..n].chunks_mut(size) {
                let mut code = b.get(code_bits[g.len()] as u32);
                for v in g {
                    *v = (code % base) as u8;
                    code /= base;
                }
            }
        }
        for (e, &hi) in u.ep[..n].iter_mut().zip(&high) {
            *e = b.get(bits as u32) as u8 | (hi as u32).wrapping_shl(bits as u32) as u8;
        }
        let p = u.partition();
        let planes = 1 + md.dual as usize;
        for i in 0..16 {
            let nb = md.weight_bits as u32 - p.is_anchor(md.subsets(), i) as u32;
            for w in &mut u.weights[i * planes..(i + 1) * planes] {
                *w = b.get(nb) as u8;
            }
        }
        Some(u)
    }

    /// The position in [`Uastc::ep`] of subset `s`'s low endpoint in stored channel `k`.
    #[inline(always)]
    fn at(md: &Mode, s: usize, k: usize) -> usize {
        2 * (s * md.comps as usize + k)
    }

    /// The stored channel the second plane drives, if the block has two planes.
    #[inline(always)]
    fn second(&self, md: &Mode) -> Option<usize> {
        md.dual.then_some(if md.comps == 2 { 1 } else { self.ccs as usize })
    }

    /// The same block with every anchor weight's top bit clear, as [`Uastc::pack`] needs: where it
    /// is set, the subset's endpoints are swapped and its weights inverted (each plane on its own).
    pub fn canonical(mut self) -> Self {
        let md = self.info();
        if self.mode == SOLID {
            return self;
        }
        let p = self.partition();
        let planes = 1 + md.dual as usize;
        let top = (1u8 << md.weight_bits) - 1;
        let half = 1u8 << (md.weight_bits - 1);
        let second = self.second(md);
        for s in 0..md.subsets() {
            for pl in 0..planes {
                if self.weights[p.anchors[s] as usize * planes + pl] < half {
                    continue;
                }
                for i in (0..16).filter(|&i| p.subset(i) == s) {
                    let w = &mut self.weights[i * planes + pl];
                    *w = top - *w;
                }
                for k in 0..md.comps as usize {
                    if (second == Some(k)) == (pl == 1) {
                        let a = Self::at(md, s, k);
                        self.ep.swap(a, a + 1);
                    }
                }
            }
        }
        self
    }

    /// The endpoints as 8-bit RGBA, by subset (not for [`SOLID`]).
    pub fn endpoints(&self) -> [[Rgba; 2]; 3] {
        let md = self.info();
        let r = range(md.color_quant);
        let mut out = [[[255u8; 4]; 2]; 3];
        for (s, o) in out.iter_mut().enumerate().take(md.subsets()) {
            for (e, c) in o.iter_mut().enumerate() {
                let v = |k: usize| r.value[r.rank[self.ep[Self::at(md, s, k) + e] as usize] as usize];
                *c = match md.comps {
                    2 => [v(0), v(0), v(0), v(1)],
                    3 => [v(0), v(1), v(2), 255],
                    _ => [v(0), v(1), v(2), v(3)],
                };
            }
        }
        out
    }

    /// Decodes the block with `lerp(low, high, weight)` for each channel, weights 0..=64.
    #[inline(always)]
    fn decode_with(&self, lerp: impl Fn(u32, u32, u32) -> u32, out: &mut Block) {
        if self.mode == SOLID {
            out.fill(self.solid);
            return;
        }
        let md = self.info();
        let p = self.partition();
        let ep = self.endpoints();
        let wt = &WEIGHT_UNQUANT[md.weight_quant as usize];
        let planes = 1 + md.dual as usize;
        for (i, t) in out.iter_mut().enumerate() {
            let [lo, hi] = &ep[p.subset(i)];
            let w0 = wt[self.weights[i * planes] as usize] as u32;
            let mut w = [w0; 4];
            if md.dual {
                w[self.ccs as usize] = wt[self.weights[i * 2 + 1] as usize] as u32;
            }
            for c in 0..4 {
                t[c] = lerp(lo[c] as u32, hi[c] as u32, w[c]) as u8;
            }
        }
    }

    /// Decodes as hardware does a [`to_astc`] or (but for its endpoints) [`to_bc7`] block.
    pub fn decode(&self, out: &mut Block) {
        self.decode_with(lerp, out);
    }

    /// Decodes as the specification does.
    pub fn decode_reference(&self, out: &mut Block) {
        self.decode_with(
            |l, h, w| {
                let (l, h) = (l * 257, h * 257);
                ((l * (64 - w) + h * w + 32) >> 6) >> 8
            },
            out,
        );
    }

    /// The ASTC block with exactly this block's texels.
    pub fn to_astc(&self) -> [u8; 16] {
        if self.mode == SOLID {
            // A void extent: no extent coordinates, the color as UNORM16.
            let color = (0..4).fold(0u64, |v, c| v | (self.solid[c] as u64 * 257) << (16 * c));
            return ((color as u128) << 64 | 0xFFFF_FFFF_FFFF_FDFC).to_le_bytes();
        }
        let md = self.info();
        let p = self.partition();
        let planes = 1 + md.dual as usize;
        let mut sym = Symbolic {
            mode: BlockMode {
                gx: 4,
                gy: 4,
                quant: md.weight_quant,
                dual: md.dual,
            },
            partitions: md.subsets() as u8,
            seed: p.seed,
            cems: [md.cem(); 4],
            ccs: if md.dual { self.ccs } else { 0 },
            colors: self.ep,
            color_quant: md.color_quant,
            weights: [0; 64],
        };
        sym.weights[..32].copy_from_slice(&self.weights);
        if md.comps > 2 {
            // ASTC reads endpoints whose second color sums lower as blue-contracted: swap those,
            // which with inverted weights is the same block.
            let ep = self.endpoints();
            let sum = |c: Rgba| c[0] as u32 + c[1] as u32 + c[2] as u32;
            let top = (1u8 << md.weight_bits) - 1;
            for s in 0..md.subsets() {
                if sum(ep[s][1]) >= sum(ep[s][0]) {
                    continue;
                }
                for k in 0..md.comps as usize {
                    let a = Self::at(md, s, k);
                    sym.colors.swap(a, a + 1);
                }
                for i in (0..16).filter(|&i| p.subset(i) == s) {
                    for w in &mut sym.weights[i * planes..(i + 1) * planes] {
                        *w = top - *w;
                    }
                }
            }
        }
        sym.write()
            .expect("every UASTC mode is a valid ASTC block")
            .to_le_bytes()
    }

    /// The BC7 block a Basis Universal transcoder makes of this one.
    pub fn to_bc7(&self) -> Bc7Block {
        let mut o = Bc7Block {
            mode: 6,
            partition: 0,
            rotation: 0,
            idx_sel: 0,
            ep: [[[0; 4]; 2]; 3],
            pbits: [[0; 2]; 3],
            idx: [0; 16],
            idx2: [0; 16],
        };
        if self.mode == SOLID {
            solid_bc7(self.solid, &mut o);
            return o;
        }
        let md = self.info();
        let p = self.partition();
        let ep = self.endpoints();
        o.partition = p.bc7;
        match self.mode {
            0 | 5 | 10 | 12 | 14 | 15 | 18 => {
                (o.ep[0], o.pbits[0]) = PBITS7.unique(&ep[0], if md.comps == 3 { 3 } else { 4 });
                const TWO: [u8; 4] = [0, 5, 10, 15];
                const THREE: [u8; 8] = [0, 2, 4, 6, 9, 11, 13, 15];
                const FIVE: [u8; 32] = [
                    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 7, 8, 9, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14,
                    15, 15,
                ];
                for i in 0..16 {
                    let w = self.weights[i];
                    o.idx[i] = match md.weight_bits {
                        2 => TWO[w as usize],
                        3 => THREE[w as usize],
                        5 => FIVE[w as usize],
                        _ => w,
                    };
                }
            }
            6 | 11 | 13 | 17 => {
                o.mode = 5;
                o.rotation = (self.ccs + 1) & 3;
                for e in 0..2 {
                    // BC7 swaps the second plane's channel with alpha.
                    let mut c = ep[0][e];
                    c.swap(self.ccs as usize, 3);
                    let seven = |v: u8| ((v as u32 * 127 + 127) / 255) as u8;
                    o.ep[0][e] = [seven(c[0]), seven(c[1]), seven(c[2]), c[3]];
                }
                let up = if self.mode == 13 { 3 } else { 1 };
                for i in 0..16 {
                    o.idx[i] = self.weights[2 * i] * up;
                    o.idx2[i] = self.weights[2 * i + 1] * up;
                }
            }
            _ => {
                let subsets = match self.mode {
                    1 | 4 => (3, 2),
                    2 => (1, 2),
                    3 | 7 => (2, 3),
                    _ => (7, 2),
                };
                o.mode = subsets.0;
                for s in 0..subsets.1 {
                    let e = &ep[p.from_astc[s] as usize];
                    (o.ep[s], o.pbits[s]) = match o.mode {
                        3 => PBITS7.unique(e, 3),
                        1 => PBITS6.shared(e),
                        7 => PBITS5.unique(e, 4),
                        _ => {
                            let five = |v: u8| ((v as u32 * 31 + 127) / 255) as u8;
                            (e.map(|c| [five(c[0]), five(c[1]), five(c[2]), 0]), [0; 2])
                        }
                    };
                }
                o.idx.copy_from_slice(&self.weights[..16]);
            }
        }
        clear_anchors(&mut o);
        o
    }
}

/// Makes a BC7 block's anchor indices storable: where the top bit is set, the subset's endpoints
/// are swapped and its indices inverted.
fn clear_anchors(b: &mut Bc7Block) {
    let (ns, bits) = match b.mode {
        6 => (1, 4),
        5 => (1, 2),
        1 => (2, 3),
        3 | 7 => (2, 2),
        _ => (3, 2),
    };
    let (top, half) = ((1u8 << bits) - 1, 1u8 << (bits - 1));
    let anchors = crate::bc7::anchors(ns, b.partition);
    for s in 0..ns as usize {
        if b.idx[anchors[s]] < half {
            continue;
        }
        for i in (0..16).filter(|&i| crate::bc7::subset_of(ns, b.partition, i) == s) {
            b.idx[i] = top - b.idx[i];
        }
        let [lo, hi] = &mut b.ep[s];
        for c in 0..if b.mode == 5 { 3 } else { 4 } {
            std::mem::swap(&mut lo[c], &mut hi[c]);
        }
        b.pbits[s].swap(0, 1);
    }
    if b.mode == 5 && b.idx2[0] >= half {
        for v in &mut b.idx2 {
            *v = top - *v;
        }
        let [lo, hi] = &mut b.ep[0];
        std::mem::swap(&mut lo[3], &mut hi[3]);
    }
}

/// How 8-bit endpoints become BC7 endpoints with a p-bit: for each p-bit and 8-bit value, the
/// stored channel and the terms the specification's p-bit choice sums. The sums are floating point
/// there, and near ties follow its rounding, so the terms are precomputed in the same operations.
struct PbitTable {
    q: [[u8; 256]; 2],
    unique: [[f32; 256]; 2],
    shared: [[f32; 256]; 2],
}

impl PbitTable {
    /// The table for endpoints of `total` bits, the p-bit included.
    const fn new(total: u32) -> Self {
        let mut t = PbitTable {
            q: [[0; 256]; 2],
            unique: [[0.0; 256]; 2],
            shared: [[0.0; 256]; 2],
        };
        let top = (1i32 << total) - 1;
        let mut p = 0;
        while p < 2 {
            let mut v = 0;
            while v < 256 {
                let x = v as f32 / 255.0;
                let mut q = ((x * top as f32 - p as f32) / 2.0 + 0.5) as i32 * 2 + p as i32;
                if q < p as i32 {
                    q = p as i32;
                }
                if q > top - 1 + p as i32 {
                    q = top - 1 + p as i32;
                }
                let wide = (q as u32) << (8 - total);
                let scaled = (wide | wide >> total) as f32;
                t.q[p][v] = (q >> 1) as u8;
                let u = scaled - x * 255.0;
                t.unique[p][v] = u * u;
                let s = scaled / 255.0 - x;
                t.shared[p][v] = s * s;
                v += 1;
            }
            p += 1;
        }
        t
    }

    fn quantize(&self, c: Rgba, p: usize) -> Rgba {
        c.map(|v| self.q[p][v as usize])
    }

    /// Each endpoint with its own p-bit, chosen over the first `comps` channels.
    fn unique(&self, e: &[Rgba; 2], comps: usize) -> ([Rgba; 2], [u8; 2]) {
        let one = |c: Rgba| {
            let err = |p: usize| c[..comps].iter().fold(0f32, |a, &v| a + self.unique[p][v as usize]);
            let p = (err(1) < err(0)) as usize;
            // A channel the endpoints do not store is opaque.
            let mut q = self.quantize(c, p);
            if comps == 3 {
                q[3] = 127;
            }
            (q, p as u8)
        };
        let ((a, pa), (b, pb)) = (one(e[0]), one(e[1]));
        ([a, b], [pa, pb])
    }

    /// Both endpoints with one p-bit, chosen over RGB.
    fn shared(&self, e: &[Rgba; 2]) -> ([Rgba; 2], [u8; 2]) {
        let err = |p: usize| {
            (0..3).fold(0f32, |a, c| {
                a + (self.shared[p][e[0][c] as usize] + self.shared[p][e[1][c] as usize])
            })
        };
        let p = (err(1) < err(0)) as usize;
        (e.map(|c| self.quantize(c, p)), [p as u8; 2])
    }
}

static PBITS7: PbitTable = PbitTable::new(8);
static PBITS6: PbitTable = PbitTable::new(7);
static PBITS5: PbitTable = PbitTable::new(6);

/// The BC7 endpoints whose blend at a fixed index is nearest each 8-bit value.
struct SolidBc7 {
    /// Mode 6 at index 5, by p-bit: (low, high, squared error).
    six: [[(u8, u8, u16); 256]; 2],
    /// Mode 5 at index 1: (low, high).
    five: [(u8, u8); 256],
}

/// A constant color as BC7: mode 6 where it is exact, else mode 5.
fn solid_bc7(c: Rgba, o: &mut Bc7Block) {
    static T: std::sync::OnceLock<Box<SolidBc7>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        // For each value, the first pair (low endpoint first) with the least error.
        let table = |widen: &dyn Fn(u32) -> u32| -> Vec<(u8, u8, u16)> {
            let mut best = vec![(0u8, 0u8, u16::MAX); 256];
            for l in 0..128u32 {
                for h in 0..128u32 {
                    // Both modes' index has weight 21.
                    let k = ((widen(l) * 43 + widen(h) * 21 + 32) >> 6) as i32;
                    // No value farther than this improves on what exact pairs leave.
                    for v in (k - 4).max(0)..=(k + 4).min(255) {
                        let e = ((k - v) * (k - v)) as u16;
                        let b = &mut best[v as usize];
                        if e < b.2 {
                            *b = (l as u8, h as u8, e);
                        }
                    }
                }
            }
            best
        };
        let six = |p: u32| table(&move |x| x << 1 | p).try_into().expect("256 values");
        let five = table(&|x| x << 1 | x >> 6);
        Box::new(SolidBc7 {
            six: [six(0), six(1)],
            five: std::array::from_fn(|v| (five[v].0, five[v].1)),
        })
    });
    let err = |p: usize| c.iter().map(|&v| t.six[p][v as usize].2 as u32).sum::<u32>();
    let (e0, e1) = (err(0), err(1));
    if e0 > 0 && e1 > 0 {
        o.mode = 5;
        for k in 0..3 {
            (o.ep[0][0][k], o.ep[0][1][k]) = t.five[c[k] as usize];
        }
        (o.ep[0][0][3], o.ep[0][1][3]) = (c[3], c[3]);
        o.idx = [1; 16];
    } else {
        let p = (e1 < e0) as usize;
        for k in 0..4 {
            (o.ep[0][0][k], o.ep[0][1][k], _) = t.six[p][c[k] as usize];
        }
        o.pbits[0] = [p as u8; 2];
        o.idx = [5; 16];
    }
}

/// One channel between two endpoints at weight `w` (0..=64), rounded, as BC7 and sRGB ASTC decode
/// it.
#[inline(always)]
pub(crate) fn lerp(l: u32, h: u32, w: u32) -> u32 {
    (l * (64 - w) + h * w + 32) >> 6
}

fn block_bytes(raw: &[u8]) -> &[u8; 16] {
    raw[..16].try_into().expect("a UASTC block is 16 bytes")
}

/// Decodes one block as hardware does its ASTC transcode ([`ERROR`] if invalid).
pub fn decode(raw: &[u8], out: &mut Block) {
    match Uastc::unpack(block_bytes(raw)) {
        Some(u) => u.decode(out),
        None => out.fill(ERROR),
    }
}

/// Decodes one block as the specification does ([`ERROR`] if invalid).
pub fn decode_reference(raw: &[u8], out: &mut Block) {
    match Uastc::unpack(block_bytes(raw)) {
        Some(u) => u.decode_reference(out),
        None => out.fill(ERROR),
    }
}

/// Whether any of the raw blocks `data` has alpha other than 255.
pub fn has_alpha(data: &[u8]) -> bool {
    data.as_chunks::<16>().0.iter().any(|raw| {
        Uastc::unpack(raw).is_some_and(|u| {
            if u.mode == SOLID {
                u.solid[3] != 255
            } else {
                u.info().has_alpha()
            }
        })
    })
}

/// Transcodes one block to ASTC 4x4 without loss (`None` if invalid).
pub fn to_astc(raw: &[u8]) -> Option<[u8; 16]> {
    Some(Uastc::unpack(block_bytes(raw))?.to_astc())
}

/// Transcodes one block to BC7, as a Basis Universal transcoder does (`None` if invalid).
pub fn to_bc7(raw: &[u8]) -> Option<[u8; 16]> {
    Some(crate::bc7::pack(&Uastc::unpack(block_bytes(raw))?.to_bc7()))
}

#[cfg(test)]
mod tests;
