//! The UASTC LDR 4x4 mode and partition tables, from the public-domain UASTC specification.

use crate::astc::LAYOUT;

/// The mode of a constant-color block.
pub const SOLID: u8 = 8;
/// Modes a valid block can have (code 19 is reserved).
pub const MODES: usize = 19;

/// Which partition patterns a mode picks from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Patterns {
    /// One subset.
    One,
    /// [`TWO`]: two subsets, the same split in ASTC and BC7.
    Two,
    /// [`THREE`]: three subsets.
    Three,
    /// [`SEVEN`]: two ASTC subsets, a BC7 three-subset pattern with two subsets made equal.
    Seven,
}

/// One UASTC mode.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// The mode's prefix code (first bit in bit 0) and its length.
    pub code: u8,
    pub code_len: u8,
    /// Bits per weight.
    pub weight_bits: u8,
    /// The ISE range of the weights ([`crate::astc::RANGES`]).
    pub weight_quant: u8,
    /// The ISE range of the endpoints.
    pub color_quant: u8,
    pub patterns: Patterns,
    /// Two weight planes.
    pub dual: bool,
    /// Endpoint channels: 2 (luminance, alpha), 3 (RGB) or 4 (RGBA).
    pub comps: u8,
    /// Has the ETC1 bias hint and the second BC1 hint (modes 10-12 lack both).
    pub long_hints: bool,
}

impl Mode {
    pub const fn subsets(&self) -> usize {
        match self.patterns {
            Patterns::One => 1,
            Patterns::Two | Patterns::Seven => 2,
            Patterns::Three => 3,
        }
    }

    /// Endpoint values in a block.
    pub const fn values(&self) -> usize {
        self.comps as usize * 2 * self.subsets()
    }

    /// Whether the mode stores alpha (and so an ETC2 EAC hint).
    pub const fn has_alpha(&self) -> bool {
        self.comps != 3
    }

    /// Whether the second plane's channel is stored (mode 17's is always alpha).
    pub const fn has_ccs(&self) -> bool {
        self.dual && self.comps != 2
    }

    /// The ASTC color endpoint mode: luminance+alpha, RGB or RGBA, direct.
    pub const fn cem(&self) -> u8 {
        match self.comps {
            2 => 4,
            3 => 8,
            _ => 12,
        }
    }

    /// (kind, bits) of the endpoints' ISE range.
    pub const fn color_layout(&self) -> (u8, u8) {
        LAYOUT[self.color_quant as usize]
    }
}

#[expect(clippy::too_many_arguments, reason = "a table row")]
const fn mode(
    code: u8,
    code_len: u8,
    weight_bits: u8,
    color_quant: u8,
    patterns: Patterns,
    dual: bool,
    comps: u8,
    long_hints: bool,
) -> Mode {
    Mode {
        code,
        code_len,
        weight_bits,
        weight_quant: [0, 0, 2, 5, 8, 11][weight_bits as usize],
        color_quant,
        patterns,
        dual,
        comps,
        long_hints,
    }
}

/// Every mode. [`SOLID`] has no endpoints or weights; its entry only holds the code.
pub const MODE: [Mode; MODES] = {
    use Patterns::{One, Seven, Three, Two};
    [
        mode(0x01, 4, 4, 19, One, false, 3, true),
        mode(0x35, 6, 2, 20, One, false, 3, true),
        mode(0x1D, 5, 3, 8, Two, false, 3, true),
        mode(0x03, 5, 2, 7, Three, false, 3, true),
        mode(0x13, 5, 2, 12, Two, false, 3, true),
        mode(0x0B, 5, 3, 20, One, false, 3, true),
        mode(0x1B, 5, 2, 18, One, true, 3, true),
        mode(0x07, 5, 2, 12, Seven, false, 3, true),
        mode(0x17, 5, 1, 20, One, false, 4, false),
        mode(0x0F, 5, 2, 8, Two, false, 4, true),
        mode(0x02, 3, 4, 13, One, false, 4, false),
        mode(0x00, 2, 2, 13, One, true, 4, false),
        mode(0x06, 3, 3, 19, One, false, 4, false),
        mode(0x1F, 5, 1, 20, One, true, 4, true),
        mode(0x0D, 5, 2, 20, One, false, 4, true),
        mode(0x05, 7, 4, 20, One, false, 2, true),
        mode(0x15, 6, 2, 20, Two, false, 2, true),
        mode(0x25, 6, 2, 20, One, true, 2, true),
        mode(0x09, 4, 5, 11, One, false, 3, true),
    ]
};

/// The mode of each value of a block's low seven bits (19: reserved).
pub const MODE_OF: [u8; 128] = {
    let mut t = [MODES as u8; 128];
    let mut i = 0;
    while i < 128 {
        let mut m = 0;
        while m < MODES {
            if i & ((1 << MODE[m].code_len) - 1) == MODE[m].code as usize {
                t[i] = m as u8;
            }
            m += 1;
        }
        i += 1;
    }
    t
};

/// A partition pattern shared by ASTC and BC7.
#[derive(Clone, Copy, Debug)]
pub struct Pattern {
    /// The subset of texel `i` in bits `2i..2i+2`, numbered as ASTC does.
    pub codes: u32,
    /// The ASTC partition seed.
    pub seed: u16,
    /// The BC7 partition.
    pub bc7: u8,
    /// The ASTC subset that each BC7 subset takes its endpoints from.
    pub from_astc: [u8; 3],
    /// Each subset's first texel, whose weights are stored without their top bit.
    pub anchors: [u8; 3],
}

impl Pattern {
    #[inline(always)]
    pub const fn subset(&self, i: usize) -> usize {
        (self.codes >> (2 * i) & 3) as usize
    }

    /// The subset texel `i` is the anchor of, if any, for a pattern of `n` subsets.
    #[inline(always)]
    pub const fn is_anchor(&self, n: usize, i: usize) -> bool {
        self.anchors[self.subset(i)] as usize == i && self.subset(i) < n
    }
}

/// One subset, for modes without a pattern.
pub const WHOLE: Pattern = Pattern {
    codes: 0,
    seed: 0,
    bc7: 0,
    from_astc: [0; 3],
    anchors: [0; 3],
};

const fn with_anchors(codes: u32, seed: u16, bc7: u8, from_astc: [u8; 3]) -> Pattern {
    let mut p = Pattern {
        codes,
        seed,
        bc7,
        from_astc,
        anchors: [0; 3],
    };
    let mut i = 16;
    while i > 0 {
        i -= 1;
        p.anchors[p.subset(i)] = i as u8;
    }
    p
}

/// A two-subset pattern given as a bit per texel.
const fn two(bits: u16, seed: u16, bc7: u8, from_astc: [u8; 3]) -> Pattern {
    let mut codes = 0u32;
    let mut i = 0;
    while i < 16 {
        codes |= ((bits >> i & 1) as u32) << (2 * i);
        i += 1;
    }
    with_anchors(codes, seed, bc7, from_astc)
}

/// The two-subset patterns of modes 2, 4, 9 and 16: (subset bits, ASTC seed, BC7 partition,
/// whether BC7 numbers the subsets the other way round).
const TWO_ROWS: [(u16, u16, u8, bool); 30] = [
    (0xCCCC, 28, 0, false),
    (0x8888, 20, 1, false),
    (0x1111, 16, 2, true),
    (0xECC8, 29, 3, false),
    (0x377F, 91, 4, true),
    (0xFEEC, 9, 5, false),
    (0x0137, 107, 6, true),
    (0x137F, 72, 7, true),
    (0xC800, 149, 8, false),
    (0x0013, 204, 9, true),
    (0xFE80, 50, 10, false),
    (0x17FF, 114, 11, true),
    (0x0017, 496, 12, true),
    (0x00FF, 17, 13, true),
    (0xFFF0, 78, 14, false),
    (0x0FFF, 39, 15, true),
    (0xFF71, 252, 17, true),
    (0x8EFF, 828, 18, true),
    (0x08CE, 43, 19, false),
    (0x008C, 156, 20, false),
    (0x7310, 116, 21, false),
    (0xCEFF, 210, 22, true),
    (0x7331, 476, 23, true),
    (0x088C, 273, 24, false),
    (0xCEEF, 684, 25, true),
    (0x6666, 359, 26, false),
    (0xF00F, 246, 29, true),
    (0x5555, 195, 32, true),
    (0x0F0F, 694, 33, true),
    (0x36C9, 524, 52, true),
];

pub static TWO: [Pattern; 30] = {
    let mut t = [WHOLE; 30];
    let mut i = 0;
    while i < 30 {
        let (bits, seed, bc7, inv) = TWO_ROWS[i];
        t[i] = two(bits, seed, bc7, if inv { [1, 0, 0] } else { [0, 1, 0] });
        i += 1;
    }
    t
};

/// The three-subset patterns of mode 3: (codes, ASTC seed, BC7 partition, the BC7 subset each
/// ASTC subset becomes).
const THREE_ROWS: [(u32, u16, u8, [u8; 3]); 11] = [
    (0xA5A5_0000, 260, 4, [0, 1, 2]),
    (0xAA00_5555, 74, 8, [1, 0, 2]),
    (0xAA00_0055, 32, 9, [1, 0, 2]),
    (0x0000_AA55, 156, 10, [2, 0, 1]),
    (0x2525_2525, 183, 11, [2, 0, 1]),
    (0x9494_9494, 15, 12, [0, 1, 2]),
    (0x5858_5858, 745, 13, [0, 2, 1]),
    (0x5656_0202, 0, 20, [1, 2, 0]),
    (0x9292_9292, 335, 35, [1, 2, 0]),
    (0x55AA_0055, 902, 36, [1, 0, 2]),
    (0xA050_50A0, 254, 57, [0, 1, 2]),
];

pub static THREE: [Pattern; 11] = {
    let mut t = [WHOLE; 11];
    let mut i = 0;
    while i < 11 {
        let (codes, seed, bc7, to) = THREE_ROWS[i];
        let mut from = [0u8; 3];
        let mut s = 0;
        while s < 3 {
            from[to[s] as usize] = s as u8;
            s += 1;
        }
        t[i] = with_anchors(codes, seed, bc7, from);
        i += 1;
    }
    t
};

/// Mode 7's patterns: (subset bits, ASTC seed, BC7 three-subset partition, the ASTC subset each
/// BC7 subset takes).
const SEVEN_ROWS: [(u16, u16, u8, [u8; 3]); 19] = {
    // How the specification's `k` folds three BC7 subsets into two.
    const K: [[u8; 3]; 6] = [[0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 0, 1]];
    [
        (0x00F0, 36, 10, K[4]),
        (0x4444, 48, 11, K[4]),
        (0x0133, 61, 0, K[3]),
        (0xCC80, 137, 2, K[4]),
        (0xF0FF, 161, 8, K[5]),
        (0x2222, 183, 13, K[4]),
        (0xFFC8, 226, 1, K[2]),
        (0xCCCE, 281, 33, K[2]),
        (0x3C03, 302, 40, K[3]),
        (0x00EE, 307, 20, K[4]),
        (0x7700, 479, 21, K[0]),
        (0x3003, 495, 58, K[3]),
        (0x00CE, 593, 3, K[0]),
        (0xFF80, 594, 32, K[2]),
        (0x6FFF, 605, 59, K[1]),
        (0x1333, 799, 34, K[3]),
        (0x11FF, 812, 20, K[1]),
        (0x136C, 988, 14, K[4]),
        (0x00EF, 993, 31, K[3]),
    ]
};

pub static SEVEN: [Pattern; 19] = {
    let mut t = [WHOLE; 19];
    let mut i = 0;
    while i < 19 {
        let (bits, seed, bc7, from) = SEVEN_ROWS[i];
        t[i] = two(bits, seed, bc7, from);
        i += 1;
    }
    t
};

/// The patterns a mode's pattern field indexes.
pub fn patterns(p: Patterns) -> &'static [Pattern] {
    match p {
        Patterns::One => std::slice::from_ref(&WHOLE),
        Patterns::Two => &TWO,
        Patterns::Three => &THREE,
        Patterns::Seven => &SEVEN,
    }
}

/// An endpoint range in value order: the codes ISE stores are not monotonic for ranges with trits
/// or quints, so the encoder works on ranks.
pub struct Range {
    /// Levels in the range.
    pub n: u16,
    /// The 8-bit value of each rank.
    pub value: [u8; 256],
    /// The ISE code of each rank.
    pub code: [u8; 256],
    /// The rank of each ISE code.
    pub rank: [u8; 256],
    /// The rank whose value is nearest each 8-bit value.
    pub near: [u8; 256],
}

impl Range {
    fn new(q: usize) -> Self {
        let n = crate::astc::RANGES[q];
        let unq = &crate::astc::COLOR_UNQUANT[q];
        let mut codes: Vec<u8> = (0..n).map(|c| c as u8).collect();
        codes.sort_by_key(|&c| unq[c as usize]);
        let mut r = Range {
            n,
            value: [0; 256],
            code: [0; 256],
            rank: [0; 256],
            near: [0; 256],
        };
        for (i, &c) in codes.iter().enumerate() {
            r.value[i] = unq[c as usize];
            r.code[i] = c;
            r.rank[c as usize] = i as u8;
        }
        for v in 0..256usize {
            let best = (0..n as usize).min_by_key(|&i| (r.value[i] as i32 - v as i32).abs());
            r.near[v] = best.expect("a range has levels") as u8;
        }
        r
    }
}

/// The [`Range`] of ISE range `q` (6 levels and up).
pub fn range(q: u8) -> &'static Range {
    static T: std::sync::OnceLock<Vec<Range>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| (crate::astc::MIN_COLOR_RANGE..21).map(Range::new).collect());
    &t[q as usize - crate::astc::MIN_COLOR_RANGE]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astc::partition_of;
    use crate::bc7::subset_of;

    /// Every pattern is ASTC's for its seed, and BC7's for its partition once the subsets are
    /// renumbered.
    #[test]
    fn patterns_match_astc_and_bc7() {
        for (kind, n, ns7) in [(Patterns::Two, 2, 2), (Patterns::Three, 3, 3), (Patterns::Seven, 2, 3)] {
            for (k, p) in patterns(kind).iter().enumerate() {
                for i in 0..16usize {
                    let astc = partition_of(p.seed as u32, i as u32 % 4, i as u32 / 4, n, 16);
                    assert_eq!(p.subset(i), astc as usize, "{kind:?} {k} texel {i}: ASTC");
                    let b = subset_of(ns7, p.bc7, i);
                    assert_eq!(p.subset(i), p.from_astc[b] as usize, "{kind:?} {k} texel {i}: BC7");
                }
                for s in 0..n as usize {
                    let first = (0..16).find(|&i| p.subset(i) == s).unwrap();
                    assert_eq!(p.anchors[s] as usize, first);
                }
            }
        }
    }

    #[test]
    fn mode_codes_are_a_prefix_code() {
        for (m, md) in MODE.iter().enumerate() {
            let n = MODE_OF.iter().filter(|&&x| x as usize == m).count();
            assert_eq!(n, 128 >> md.code_len, "mode {m}");
        }
        assert_eq!(MODE_OF[0x45], 19);
        assert_eq!(MODE_OF.iter().filter(|&&x| x == 19).count(), 1);
    }

    #[test]
    fn ranges_are_sorted_and_invert() {
        for q in [7, 8, 11, 12, 13, 18, 19, 20] {
            let r = range(q);
            let n = r.n as usize;
            assert!(r.value[..n].windows(2).all(|w| w[0] < w[1]));
            for i in 0..n {
                assert_eq!(r.rank[r.code[i] as usize] as usize, i);
                assert_eq!(r.near[r.value[i] as usize] as usize, i);
            }
        }
    }
}
