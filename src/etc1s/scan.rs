//! Searches of a selector codebook, 32 patterns at a time.
//!
//! A pattern's error for a block is the sum of eight table lookups, one per pair of texels, and a
//! pair's four bits fit the byte shuffles every SIMD instruction set has. So the lookups are first
//! done on bytes: tables rounded down and scaled so that a byte overflows about where the pattern
//! is too bad to be of use. What is left, a few patterns in a thousand, gets its exact error. The
//! byte sums are never too high, so nothing is missed: a search finds what looking at every pattern
//! would.

use super::Selectors;

/// Patterns looked at together.
pub(super) const WIDTH: usize = 32;

/// Patterns by pair of texels: `[p][k]` is pattern `k`'s bits for pair `p`.
pub(super) type Chunk = [[u8; WIDTH]; 8];

/// Bits of pair `p` in pattern `s`.
#[inline(always)]
fn nibble(s: Selectors, p: usize) -> usize {
    (s.0 >> (4 * p) & 15) as usize
}

#[inline(always)]
pub(super) fn set(c: &mut Chunk, k: usize, s: Selectors) {
    for (p, c) in c.iter_mut().enumerate() {
        c[k] = nibble(s, p) as u8;
    }
}

/// Lays `codes` out for [`Pairs::search`]. The last chunk is filled up with pattern 0.
pub(super) fn chunks(codes: &[Selectors]) -> Vec<Chunk> {
    codes
        .chunks(WIDTH)
        .map(|codes| {
            let mut c = [[0u8; WIDTH]; 8];
            for (k, &s) in codes.iter().enumerate() {
                set(&mut c, k, s);
            }
            c
        })
        .collect()
}

/// An instruction set and its byte shuffles.
pub(super) trait Shuffle {
    /// Runs `f` compiled with the instruction set. `f` and what it calls must be
    /// `#[inline(always)]`, or they are compiled without.
    #[inline(always)]
    fn run<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    /// A bit for each of the 32 patterns whose lookups in `t`, added up and stopping at 255, come
    /// to less than `limit`.
    fn under(c: &Chunk, t: &[[u8; 16]; 8], limit: u8) -> u32;
}

/// For processors without a byte shuffle (x86-64 before SSSE3): one pattern at a time. The tests compare the
/// others with it.
#[cfg(any(
    test,
    not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))
))]
pub(super) struct Portable;

#[cfg(any(
    test,
    not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))
))]
impl Shuffle for Portable {
    #[inline(always)]
    fn under(c: &Chunk, t: &[[u8; 16]; 8], limit: u8) -> u32 {
        let mut sum = [0u8; WIDTH];
        for (c, t) in c.iter().zip(t) {
            for (sum, &b) in sum.iter_mut().zip(c) {
                *sum = sum.saturating_add(t[b as usize & 15]);
            }
        }
        sum.iter()
            .enumerate()
            .fold(0, |m, (k, &s)| m | ((s < limit) as u32) << k)
    }
}

/// Only for processors with AVX2 and FMA ([`crate::simd::level`]), and [`Shuffle::under`] only
/// inside [`Shuffle::run`].
#[cfg(target_arch = "x86_64")]
pub(super) struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Shuffle for Avx2 {
    #[inline(always)]
    fn run<R>(f: impl FnOnce() -> R) -> R {
        #[target_feature(enable = "avx2,fma")]
        fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: this type is only used where the processor has both.
        unsafe { avx2(f) }
    }

    #[inline(always)]
    fn under(c: &Chunk, t: &[[u8; 16]; 8], limit: u8) -> u32 {
        use std::arch::x86_64::*;
        // SAFETY: only used in functions with AVX2 enabled (see above); the loads are within the
        // arrays.
        unsafe {
            let mut sum = _mm256_setzero_si256();
            for (c, t) in c.iter().zip(t) {
                let t = _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast()));
                let c = _mm256_loadu_si256(c.as_ptr().cast());
                sum = _mm256_adds_epu8(sum, _mm256_shuffle_epi8(t, c));
            }
            // sum >= limit where the larger of the two is sum.
            let over = _mm256_cmpeq_epi8(_mm256_max_epu8(sum, _mm256_set1_epi8(limit as i8)), sum);
            !_mm256_movemask_epi8(over) as u32
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) struct Neon;

#[cfg(target_arch = "aarch64")]
impl Shuffle for Neon {
    #[inline(always)]
    fn under(c: &Chunk, t: &[[u8; 16]; 8], limit: u8) -> u32 {
        use std::arch::aarch64::*;
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        // SAFETY: every aarch64 target of this crate has NEON; the loads are within the arrays.
        unsafe {
            let mut sum = [vdupq_n_u8(0); 2];
            for (c, t) in c.iter().zip(t) {
                let t = vld1q_u8(t.as_ptr());
                for (h, sum) in sum.iter_mut().enumerate() {
                    *sum = vqaddq_u8(*sum, vqtbl1q_u8(t, vld1q_u8(c.as_ptr().add(16 * h))));
                }
            }
            let bits = vld1q_u8(BITS.as_ptr());
            let half = |s: uint8x16_t| -> u32 {
                let m = vandq_u8(vcltq_u8(s, vdupq_n_u8(limit)), bits);
                vaddv_u8(vget_low_u8(m)) as u32 | (vaddv_u8(vget_high_u8(m)) as u32) << 8
            };
            half(sum[0]) | half(sum[1]) << 16
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) struct Wasm;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Shuffle for Wasm {
    #[inline(always)]
    fn under(c: &Chunk, t: &[[u8; 16]; 8], limit: u8) -> u32 {
        use std::arch::wasm32::*;
        // SAFETY: the loads are within the arrays.
        unsafe {
            let mut sum = [u8x16_splat(0); 2];
            for (c, t) in c.iter().zip(t) {
                let t = v128_load(t.as_ptr().cast());
                for (h, sum) in sum.iter_mut().enumerate() {
                    let c = v128_load(c.as_ptr().add(16 * h).cast());
                    *sum = u8x16_add_sat(*sum, u8x16_swizzle(t, c));
                }
            }
            let half = |s: v128| u8x16_bitmask(u8x16_lt(s, u8x16_splat(limit))) as u32;
            half(sum[0]) | half(sum[1]) << 16
        }
    }
}

/// What the build's baseline has.
#[cfg(target_arch = "aarch64")]
pub(super) type Baseline = Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) type Baseline = Wasm;
#[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
pub(super) type Baseline = Portable;

/// A block's errors by pair of texels and the pair's bits, beyond the least any pattern gives.
pub(super) struct Pairs {
    floor: i32,
    t: [[i32; 16]; 8],
}

impl Pairs {
    /// From the squared errors of each texel by selector.
    #[inline(always)]
    pub(super) fn new(t: &[[i32; 16]; 4]) -> Self {
        let mut low = t[0];
        for t in &t[1..] {
            for (l, &e) in low.iter_mut().zip(t) {
                *l = (*l).min(e);
            }
        }
        let mut o = Pairs {
            floor: low.iter().sum(),
            t: [[0; 16]; 8],
        };
        for (p, o) in o.t.iter_mut().enumerate() {
            let (mut a, mut b) = ([0; 4], [0; 4]);
            for k in 0..4 {
                a[k] = t[k][2 * p] - low[2 * p];
                b[k] = t[k][2 * p + 1] - low[2 * p + 1];
            }
            for (o, b) in o.as_chunks_mut::<4>().0.iter_mut().zip(b) {
                for (o, a) in o.iter_mut().zip(a) {
                    *o = a + b;
                }
            }
        }
        o
    }

    /// The error of the block with each texel's best selector.
    #[inline(always)]
    pub(super) fn floor(&self) -> i32 {
        self.floor
    }

    #[inline(always)]
    pub(super) fn error(&self, s: Selectors) -> i32 {
        let mut e = self.floor;
        for (p, t) in self.t.iter().enumerate() {
            e += t[nibble(s, p)];
        }
        e
    }

    /// Calls `look` with every pattern of `codes`, in order, whose error may be under its chunk's
    /// `room` beyond [`Self::floor`] (and with a few that are not). `room` gets the chunk's first
    /// pattern; the search ends where it returns nothing above 0.
    #[inline(always)]
    pub(super) fn search<S: Shuffle, C>(
        &self,
        codes: &[Chunk],
        c: &mut C,
        room: impl Fn(&C, usize) -> f32,
        mut look: impl FnMut(&mut C, usize),
    ) {
        let mut bytes = [[0u8; 16]; 8];
        // The room `bytes` is scaled for: it comes to 254 there.
        let mut top = 0f32;
        for (at, chunk) in codes.iter().enumerate() {
            let room = room(c, at * WIDTH);
            if room <= 0.0 {
                return;
            }
            // As the room shrinks, the bytes get too coarse for it.
            if room > top || room < top * 0.5 {
                top = room;
                let scale = 254.0 / top;
                for (b, t) in bytes.iter_mut().zip(&self.t) {
                    for (b, &t) in b.iter_mut().zip(t) {
                        *b = (t as f32 * scale).min(255.0) as i32 as u8;
                    }
                }
            }
            // One more than needed, for the rounding here.
            let limit = (room * (254.0 / top)) as i32 + 2;
            let mut found = S::under(chunk, &bytes, limit.min(255) as u8);
            while found != 0 {
                look(c, at * WIDTH + found.trailing_zeros() as usize);
                found &= found - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    /// A search looks at every pattern under the room it is given, whatever the shuffles.
    #[test]
    fn searches_miss_nothing() {
        let mut seed = 7;
        for round in 0..200 {
            let span = 1 << (round % 16);
            let t: [[i32; 16]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| (random(&mut seed) % span) as i32));
            let pairs = Pairs::new(&t);
            let codes: Vec<Selectors> = (0..100).map(|_| Selectors(random(&mut seed))).collect();
            let exact = |s: Selectors| -> i32 { (0..16).map(|i| t[(s.0 >> (2 * i) & 3) as usize][i]).sum() };
            let errors: Vec<i32> = codes.iter().map(|&s| exact(s)).collect();
            for (&s, &e) in codes.iter().zip(&errors) {
                assert_eq!(pairs.error(s), e);
            }
            let laid = chunks(&codes);
            let mut sorted = errors.clone();
            sorted.sort_unstable();
            for limit in [sorted[0] + 1, sorted[3], sorted[50], sorted[99] + 1] {
                // The room shrinks from chunk to chunk, as in use.
                let room = |at: usize| (limit - pairs.floor()) as f32 * (1.0 - at as f32 / 400.0);
                let mut found = Vec::new();
                pairs.search::<Baseline, _>(&laid, &mut found, |_, at| room(at), Vec::push);
                assert!(found.is_sorted());
                for (k, &e) in errors.iter().enumerate() {
                    if ((e - pairs.floor()) as f32) < room(k / WIDTH * WIDTH) {
                        assert!(found.contains(&k), "round {round}: pattern {k} missed");
                    }
                }
            }
        }
    }

    /// Every instruction set gives the same answer.
    #[test]
    fn shuffles_agree() {
        let mut seed = 3;
        for _ in 0..200 {
            let c: Chunk = std::array::from_fn(|_| std::array::from_fn(|_| random(&mut seed) as u8 & 15));
            let t: [[u8; 16]; 8] = std::array::from_fn(|_| std::array::from_fn(|_| (random(&mut seed) >> 9) as u8 / 4));
            for limit in [0, 1, 90, 128, 200, 255] {
                let want = Portable::under(&c, &t, limit);
                assert_eq!(Baseline::under(&c, &t, limit), want);
                #[cfg(target_arch = "x86_64")]
                if crate::simd::level() == crate::simd::Level::Avx2 {
                    let got = Avx2::run(
                        #[inline(always)]
                        || Avx2::under(&c, &t, limit),
                    );
                    assert_eq!(got, want);
                }
            }
        }
    }
}
