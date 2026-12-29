//! ETC1S: Basis Universal's small universal format, compressed with BasisLZ.
//!
//! An ETC1S block is an ETC1 block with one base color of 5 bits a channel and one intensity table
//! for all 16 texels. A texture's blocks draw their colors ([`Endpoint`]) and their texel indices
//! ([`Selectors`]) from two codebooks shared by every mip level, so a block costs a pair of
//! entropy-coded indices: a byte or two, where [`crate::uastc`] takes most of its 16 even after
//! Zstd. Alpha is a second plane of blocks from the same codebooks.
//!
//! * [`encode`] picks the blocks, trading error for size: with ETC1S the codebooks are the
//!   compression, so there is no separate base encode.
//! * [`codec`] stores them, without loss.
//! * In an [`crate::EncodedTexture`] a block takes 16 bytes: its color as an ETC1 block, then its
//!   alpha as another ([`block_bytes`]). [`crate::ktx2`] compresses those to BasisLZ and back.

pub mod bits;
pub mod codec;
pub mod encode;
mod scan;

use crate::etc::MODIFIERS;
use crate::surface::Block;

/// A block's color: 5 bits a channel, and an ETC1 intensity table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Endpoint {
    pub rgb: [u8; 3],
    pub inten: u8,
}

/// A block's texel indices: two bits each in raster order, 0 the darkest of the block's four
/// colors and 3 the brightest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Selectors(pub u32);

/// One plane (color or alpha) of one level.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plane {
    /// Blocks across and down.
    pub nx: usize,
    pub ny: usize,
    /// In raster order.
    pub blocks: Vec<(Endpoint, Selectors)>,
}

/// ETC1's code for each selector.
const TO_ETC1: [u32; 4] = [3, 2, 0, 1];

/// The alpha half of an opaque block: every texel 255. Textures with nothing else store no alpha.
pub const OPAQUE: (Endpoint, Selectors) = (Endpoint { rgb: [31; 3], inten: 0 }, Selectors(u32::MAX));

impl Endpoint {
    /// The base color in 8 bits.
    #[inline(always)]
    pub fn base(&self) -> [i32; 3] {
        self.rgb.map(|v| (v as i32) << 3 | (v as i32) >> 2)
    }

    /// The four colors, by selector.
    #[inline(always)]
    pub fn colors(&self) -> [[i32; 3]; 4] {
        let base = self.base();
        steps(self.inten as usize).map(|m| base.map(|v| (v + m).clamp(0, 255)))
    }
}

/// An intensity table's modifiers, by selector.
#[inline(always)]
pub(crate) fn steps(inten: usize) -> [i32; 4] {
    let [a, b] = MODIFIERS[inten];
    [-b, -a, a, b]
}

impl Selectors {
    #[inline(always)]
    pub fn get(self, i: usize) -> usize {
        (self.0 >> (2 * i) & 3) as usize
    }
}

/// The ETC1 block of an endpoint and selectors.
pub fn to_etc1(e: Endpoint, s: Selectors) -> [u8; 8] {
    let mut o = [0u8; 8];
    for c in 0..3 {
        o[c] = e.rgb[c] << 3;
    }
    // Both subblocks' tables, and the differential bit.
    o[3] = e.inten << 5 | e.inten << 2 | 2;
    let mut bits = 0u32;
    for i in 0..16 {
        let code = TO_ETC1[s.get(i)];
        // ETC1 orders texels by column.
        let p = (i & 3) * 4 + (i >> 2);
        bits |= (code & 1) << p | (code >> 1) << (p + 16);
    }
    o[4..].copy_from_slice(&bits.to_be_bytes());
    o
}

/// The endpoint and selectors of an ETC1 block, or `None` if it is not an ETC1S one.
pub fn from_etc1(raw: &[u8; 8]) -> Option<(Endpoint, Selectors)> {
    let e = Endpoint {
        rgb: std::array::from_fn(|c| raw[c] >> 3),
        inten: raw[3] >> 5,
    };
    let bits = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let s = (0..16).fold(0u32, |s, i| {
        let p = (i & 3) * 4 + (i >> 2);
        let code = (bits >> p & 1) | (bits >> (p + 16) & 1) << 1;
        // The inverse of TO_ETC1.
        s | [2, 3, 1, 0][code as usize] << (2 * i)
    });
    (raw[..3].iter().all(|b| b & 7 == 0) && raw[3] & 31 == (raw[3] >> 5) << 2 | 2).then_some((e, Selectors(s)))
}

/// A block's 16 bytes: the color's ETC1 block, then the alpha's.
pub fn block_bytes(color: (Endpoint, Selectors), alpha: (Endpoint, Selectors)) -> [u8; 16] {
    let mut o = [0u8; 16];
    o[..8].copy_from_slice(&to_etc1(color.0, color.1));
    o[8..].copy_from_slice(&to_etc1(alpha.0, alpha.1));
    o
}

fn halves(raw: &[u8]) -> Option<[(Endpoint, Selectors); 2]> {
    let (h, _) = raw.as_chunks::<8>();
    Some([from_etc1(h.first()?)?, from_etc1(h.get(1)?)?])
}

/// Decodes a block's 16 bytes; blocks that are not ETC1S decode to magenta.
pub fn decode(raw: &[u8], out: &mut Block) {
    let Some([color, alpha]) = halves(raw) else {
        out.fill([255, 0, 255, 255]);
        return;
    };
    let (rgb, a) = (color.0.colors(), alpha.0.colors());
    for (i, t) in out.iter_mut().enumerate() {
        let c = rgb[color.1.get(i)];
        // Alpha is its plane's green, as loaders read it.
        let a = a[alpha.1.get(i)][1];
        *t = [c[0] as u8, c[1] as u8, c[2] as u8, a as u8];
    }
}

/// The planes of a texture's levels, largest first: (blocks across, down, raw blocks) each. Color
/// planes, and alpha planes unless every block of every level is [`OPAQUE`] (and `keep_alpha` is
/// off). `None` if a block is not ETC1S.
pub fn planes(levels: &[(usize, usize, &[u8])], keep_alpha: bool) -> Option<(Vec<Plane>, Option<Vec<Plane>>)> {
    let mut color = Vec::with_capacity(levels.len());
    let mut alpha = Vec::with_capacity(levels.len());
    let mut opaque = true;
    for &(nx, ny, data) in levels {
        let (mut c, mut a) = (Vec::new(), Vec::new());
        for raw in data.as_chunks::<16>().0 {
            let [x, y] = halves(raw)?;
            opaque &= y == OPAQUE;
            c.push(x);
            a.push(y);
        }
        color.push(Plane { nx, ny, blocks: c });
        alpha.push(Plane { nx, ny, blocks: a });
    }
    Some((color, (keep_alpha || !opaque).then_some(alpha)))
}

/// Bytes a texture's levels, as [`planes`] takes them, come to as BasisLZ. `None` if they are not
/// ETC1S blocks, or too many different ones.
pub fn packed_len(levels: &[(usize, usize, &[u8])]) -> Option<usize> {
    let (mut all, alpha) = planes(levels, false)?;
    all.extend(alpha.into_iter().flatten());
    Some(codec::pack(&all)?.len())
}

#[cfg(test)]
mod tests;
