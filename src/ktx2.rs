//! Minimal KTX 2.0 writer and reader for block-compressed 2D textures.
//!
//! Supports every [`Format`] (BCn, ETC2, EAC, ASTC LDR, UASTC, ETC1S), full mip chains, and
//! supercompression scheme 0 (none), 2 (Zstandard) or, for ETC1S and only it, 1 (BasisLZ:
//! [`crate::etc1s::codec`]). Layout follows the KTX 2.0 specification:
//!
//! ```text
//! identifier | header | index | level index | DFD | key/value data | global data | mip data (smallest first)
//! ```
//!
//! Only BasisLZ has global data: its codebooks and Huffman tables.

// Header fields are untrusted: sizes and offsets go through checked conversions and arithmetic.
#![warn(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use crate::error::{Context, Result, bail, ensure};
use crate::format::Format;
use crate::pipeline::{EncodedTexture, Level, NormalLayout};
use std::io::Read;

/// The `KTXswizzle` of a normal map stored as [`NormalLayout::Xy`]: X and Y to red and green, blue 0 and alpha 1. A
/// shader reading the stored channels takes X from green and Y from alpha (`.ga`), as for astcenc's `-normal`.
const NORMAL_SWIZZLE: &str = "ga01";

pub const IDENTIFIER: [u8; 12] = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];
pub const SCHEME_NONE: u32 = 0;
/// ETC1S codebook indices ([`crate::etc1s::codec`]).
pub const SCHEME_BASISLZ: u32 = 1;
pub const SCHEME_ZSTD: u32 = 2;

const HEADER_LEN: usize = 80;
const LEVEL_ENTRY_LEN: usize = 24;

/// KHR_DF_MODEL_UASTC, the only thing that tells a UASTC file (vkFormat 0) apart.
const MODEL_UASTC: u8 = 166;
/// KHR_DF_MODEL_ETC1S, likewise for ETC1S.
const MODEL_ETC1S: u8 = 163;

/// Bytes of the header of BasisLZ's global data, and of what it holds per image (level).
const SGD_HEADER_LEN: usize = 20;
const SGD_IMAGE_LEN: usize = 20;
/// Most blocks a BasisLZ level may have (a 32K texture): runs of equal blocks take next to no data,
/// so the data's length does not bound them.
const MAX_LZ_BLOCKS: usize = 1 << 26;

/// KHR_DF color model for each format.
fn color_model(format: Format) -> u8 {
    match format {
        Format::Bc1 => 128,                                                           // KHR_DF_MODEL_BC1A
        Format::Bc3 => 130,                                                           // KHR_DF_MODEL_BC3
        Format::Bc4 => 131,                                                           // KHR_DF_MODEL_BC4
        Format::Bc5 => 132,                                                           // KHR_DF_MODEL_BC5
        Format::Bc6h | Format::Bc6hSf16 => 133,                                       // KHR_DF_MODEL_BC6H
        Format::Bc7 => 134,                                                           // KHR_DF_MODEL_BC7
        Format::Etc2Rgb | Format::Etc2Rgba | Format::EacR11 | Format::EacRg11 => 161, // KHR_DF_MODEL_ETC2
        Format::Etc2RgbA1 | Format::EacR11Snorm | Format::EacRg11Snorm => 161,
        crate::format::astc!() => 162, // KHR_DF_MODEL_ASTC
        Format::Uastc => MODEL_UASTC,
        Format::Etc1s => MODEL_ETC1S,
    }
}

/// What a Basis Universal texture's channels hold, which loaders pick a GPU format by and only
/// these formats' descriptors record.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisChannels {
    /// Opaque color.
    #[default]
    Rgb,
    Rgba,
    /// Two independent channels, the first in red, green and blue and the second in alpha: a normal
    /// map's X and Y ([`crate::pipeline::NormalLayout::Xy`]).
    Rrrg,
}

/// Builds the Data Format Descriptor (including the leading dfdTotalSize field). Only UASTC and
/// ETC1S heed `channels`.
#[doc(hidden)]
pub fn build_dfd(format: Format, srgb: bool, channels: BasisChannels, supercompressed: bool) -> Vec<u8> {
    // (bitOffset, bitLength - 1, channelType)
    let samples: &[(u16, u8, u8)] = match format {
        Format::Bc1 => &[(0, 63, 0)],
        // Alpha (KHR_DF_CHANNEL_BC3_ALPHA), linear even in an sRGB texture, then color.
        Format::Bc3 if srgb => &[(0, 63, 15 | 0x10), (64, 63, 0)],
        Format::Bc3 => &[(0, 63, 15), (64, 63, 0)],
        Format::Bc4 => &[(0, 63, 0)],
        Format::Bc5 => &[(0, 63, 0), (64, 63, 1)],
        // KHR_DF_SAMPLE_DATATYPE_FLOAT; unsigned, or also KHR_DF_SAMPLE_DATATYPE_SIGNED.
        Format::Bc6h => &[(0, 127, 0x80)],
        Format::Bc6hSf16 => &[(0, 127, 0x80 | 0x40)],
        Format::Bc7 => &[(0, 127, 0)],
        // KHR_DF_CHANNEL_ETC2_COLOR.
        Format::Etc2Rgb => &[(0, 63, 2)],
        // KHR_DF_CHANNEL_ETC2_ALPHA (linear even in an sRGB texture), then color.
        Format::Etc2Rgba if srgb => &[(0, 63, 15 | 0x10), (64, 63, 2)],
        Format::Etc2Rgba => &[(0, 63, 15), (64, 63, 2)],
        // Color and the punch-through alpha share the same 64 bits.
        Format::Etc2RgbA1 if srgb => &[(0, 63, 2), (0, 63, 15 | 0x10)],
        Format::Etc2RgbA1 => &[(0, 63, 2), (0, 63, 15)],
        // KHR_DF_CHANNEL_ETC2_RED and _GREEN.
        Format::EacR11 => &[(0, 63, 0)],
        Format::EacRg11 => &[(0, 63, 0), (64, 63, 1)],
        // KHR_DF_SAMPLE_DATATYPE_SIGNED.
        Format::EacR11Snorm => &[(0, 63, 0x40)],
        Format::EacRg11Snorm => &[(0, 63, 0x40), (64, 63, 1 | 0x40)],
        // KHR_DF_CHANNEL_ASTC_DATA; LDR, so not float.
        crate::format::astc!() => &[(0, 127, 0)],
        // KHR_DF_CHANNEL_UASTC_RGB, _RGBA and _RRRG.
        Format::Uastc => match channels {
            BasisChannels::Rgb => &[(0, 127, 0)],
            BasisChannels::Rgba => &[(0, 127, 3)],
            BasisChannels::Rrrg => &[(0, 127, UASTC_RRRG)],
        },
        // KHR_DF_CHANNEL_ETC1S_RGB, and _AAA in blocks of their own; or _RRR and _GGG.
        Format::Etc1s => match channels {
            BasisChannels::Rgb => &[(0, 63, 0)],
            BasisChannels::Rgba => &[(0, 63, 0), (64, 63, 15)],
            BasisChannels::Rrrg => &[(0, 63, ETC1S_RRR), (64, 63, ETC1S_GGG)],
        },
    };
    let block_size = 24 + 16 * samples.len();
    let mut v = Vec::with_capacity(4 + block_size);
    v.extend_from_slice(&u32_field(4 + block_size).to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes()); // vendorId = Khronos, descriptorType = basic
    v.extend_from_slice(&2u16.to_le_bytes()); // versionNumber
    v.extend_from_slice(&u16::try_from(block_size).expect("DFD block is small").to_le_bytes());
    v.push(color_model(format));
    // colorPrimaries: BT709, or unspecified for Basis Universal's data that is not color, as
    // glTF's KHR_texture_basisu asks.
    v.push((!format.is_basis() || srgb) as u8);
    v.push(if srgb { 2 } else { 1 }); // transferFunction: sRGB or linear
    v.push(0); // flags: straight alpha
    // texelBlockDimension, stored minus one: 4x4, or the ASTC footprint.
    let (bw, bh) = format.block_dims();
    let dim = |d: u32| u8::try_from(d - 1).expect("block dimensions are at most 12");
    v.extend_from_slice(&[dim(bw), dim(bh), 0, 0]);
    // bytesPlane0 is 0 ("unsized") when the data is supercompressed.
    let bytes_plane0 = if supercompressed {
        0
    } else {
        u8::try_from(format.block_bytes()).expect("8 or 16")
    };
    v.extend_from_slice(&[bytes_plane0, 0, 0, 0, 0, 0, 0, 0]);
    for &(offset, len, channel) in samples {
        v.extend_from_slice(&offset.to_le_bytes());
        v.push(len);
        v.push(channel);
        v.extend_from_slice(&[0, 0, 0, 0]); // samplePosition
        // sampleLower and sampleUpper: the full integer range (signed: -max to max, as
        // KTX-Software writes SNORM), or 0.0 (signed: -1.0) to 1.0 for float data.
        let (lower, upper) = if channel & 0xC0 == 0xC0 {
            ((-1f32).to_bits(), 1f32.to_bits())
        } else if channel & 0x80 != 0 {
            (0u32, 1f32.to_bits())
        } else if channel & 0x40 != 0 {
            (0x8000_0000, 0x7FFF_FFFF)
        } else {
            (0, u32::MAX)
        };
        v.extend_from_slice(&lower.to_le_bytes());
        v.extend_from_slice(&upper.to_le_bytes());
    }
    v
}

/// `KHR_DF_CHANNEL_UASTC_RRRG`, `KHR_DF_CHANNEL_ETC1S_RRR` and `_GGG`: two channels that are not
/// color.
const UASTC_RRRG: u8 = 5;
const ETC1S_RRR: u8 = 3;
const ETC1S_GGG: u8 = 4;

fn push_kv(out: &mut Vec<u8>, key: &str, value: &str) {
    let len = key.len() + 1 + value.len() + 1;
    out.extend_from_slice(&u32_field(len).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.push(0);
    out.extend_from_slice(value.as_bytes());
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

/// A 32-bit header field (level count, DFD and key/value offsets and lengths): these sit before the
/// level data and stay small.
fn u32_field(v: usize) -> u32 {
    u32::try_from(v).expect("KTX2 header field fits in 32 bits")
}

fn round_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// Whether [`write()`] rearranges the blocks' bits before Zstd, without loss, which makes a file encoded without RDO
/// 4-8% smaller. Experimental: this is not part of KTX2, so only mipple reads such files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum PrepMode {
    /// Standard KTX2: raw blocks under Zstd.
    #[default]
    Off,
    /// Every level rearranged.
    On,
    /// Per level, only when the split makes it smaller.
    Auto,
}

/// Key/value entry listing the levels stored with the [`crate::prep`] transform under Zstd: one
/// `0`/`1` per level, level 0 first. Not part of the KTX2 standard: other readers will not undo it.
#[doc(hidden)]
pub const PREP_KEY: &str = "mipple.prep";

/// How [`write()`] stores a texture: `WriteOptions::default()`, with what should be different set on it.
///
/// ETC1S has a compression of its own (BasisLZ), so only [`WriteOptions::params`] matters to it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WriteOptions {
    /// Compresses each level with Zstd at this level, 19 by default. `None` stores the blocks as they are.
    pub zstd_level: Option<i32>,
    /// How the texture was encoded, for the file's `KTXwriterScParams` entry.
    pub params: Option<String>,
    /// Experimental: makes files that only mipple reads.
    pub prep: PrepMode,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self::zstd(Some(19))
    }
}

impl WriteOptions {
    /// The default options with this [`WriteOptions::zstd_level`].
    pub fn zstd(level: Option<i32>) -> Self {
        Self {
            zstd_level: level,
            params: None,
            prep: PrepMode::Off,
        }
    }
}

/// Serializes a texture with its levels.
///
/// # Errors
///
/// When `tex` has no levels, or is ETC1S that mipple did not make, with more different endpoints or selectors than a
/// file can hold.
pub fn write(tex: &EncodedTexture, opts: &WriteOptions) -> Result<Vec<u8>> {
    let WriteOptions { zstd_level, prep, .. } = *opts;
    ensure!(!tex.levels.is_empty(), Invalid, "texture has no levels");
    let mut lz = if tex.format == Format::Etc1s {
        Some(pack_basis_lz(tex)?)
    } else {
        None
    };
    let scheme = match zstd_level {
        _ if lz.is_some() => SCHEME_BASISLZ,
        Some(_) => SCHEME_ZSTD,
        None => SCHEME_NONE,
    };
    let supercompressed = scheme != SCHEME_NONE;
    let mut prepped = vec![false; tex.levels.len()];
    let payloads: Vec<Vec<u8>> = tex
        .levels
        .iter()
        .enumerate()
        .map(|(li, l)| match zstd_level {
            _ if scheme == SCHEME_BASISLZ => Ok(lz
                .as_mut()
                .map(|lz| std::mem::take(&mut lz.levels[li]))
                .unwrap_or_default()),
            Some(z) => {
                let plain = zstd::bulk::compress(&l.data, z).context("Zstd compression failed")?;
                if prep == PrepMode::Off {
                    return Ok(plain);
                }
                let t = zstd::bulk::compress(&crate::prep::forward(tex.format, &l.data), z)
                    .context("Zstd compression failed")?;
                if prep == PrepMode::On || t.len() < plain.len() {
                    prepped[li] = true;
                    Ok(t)
                } else {
                    Ok(plain)
                }
            }
            None => Ok(l.data.clone()),
        })
        .collect::<Result<_>>()?;

    let n = tex.levels.len();
    let has_alpha = || match &lz {
        Some(lz) => lz.alpha,
        None => tex.format == Format::Uastc && tex.levels.iter().any(|l| crate::uastc::has_alpha(&l.data)),
    };
    // For Basis Universal the channels say what `KTXswizzle` says for the rest (which glTF does not
    // allow, and which would be wrong once a loader has made BC5 of them).
    let rrrg = tex.format.is_basis() && tex.is_xy();
    let channels = if rrrg {
        BasisChannels::Rrrg
    } else if has_alpha() {
        BasisChannels::Rgba
    } else {
        BasisChannels::Rgb
    };
    let dfd = build_dfd(tex.format, tex.srgb, channels, supercompressed);
    let mut kvd = Vec::new();
    // Keys must be sorted by their byte values.
    if tex.is_xy() && !rrrg {
        push_kv(&mut kvd, "KTXswizzle", NORMAL_SWIZZLE);
    }
    push_kv(&mut kvd, "KTXwriter", &format!("mipple v{}", env!("CARGO_PKG_VERSION")));
    if let Some(p) = &opts.params {
        push_kv(&mut kvd, "KTXwriterScParams", p);
    }
    if prepped.iter().any(|&p| p) {
        let flags: String = prepped.iter().map(|&p| if p { '1' } else { '0' }).collect();
        push_kv(&mut kvd, PREP_KEY, &flags);
    }

    let dfd_off = HEADER_LEN + LEVEL_ENTRY_LEN * n;
    let kvd_off = dfd_off + dfd.len();
    let kvd_end = kvd_off + kvd.len();
    // Global data is aligned to 8 bytes.
    let (sgd_off, sgd): (usize, &[u8]) = match &lz {
        Some(lz) => (round_up(kvd_end, 8), &lz.global),
        None => (0, &[]),
    };
    let data_start = kvd_end.max(sgd_off + sgd.len());
    let align = if supercompressed {
        1
    } else {
        // lcm(block size, 4); block sizes are 8 or 16, both multiples of 4.
        tex.format.block_bytes()
    };

    // Mip data is stored smallest level first.
    let mut offsets = vec![0usize; n];
    let mut cur = data_start;
    for li in (0..n).rev() {
        cur = round_up(cur, align);
        offsets[li] = cur;
        cur += payloads[li].len();
    }

    let mut out = vec![0u8; cur];
    let put32 = |o: &mut Vec<u8>, at: usize, v: u32| o[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |o: &mut Vec<u8>, at: usize, v: u64| o[at..at + 8].copy_from_slice(&v.to_le_bytes());

    out[..12].copy_from_slice(&IDENTIFIER);
    put32(&mut out, 12, tex.format.vk_format(tex.srgb));
    put32(&mut out, 16, 1); // typeSize: 1 for block-compressed formats
    put32(&mut out, 20, tex.width);
    put32(&mut out, 24, tex.height);
    put32(&mut out, 28, 0); // pixelDepth
    put32(&mut out, 32, 0); // layerCount
    put32(&mut out, 36, 1); // faceCount
    put32(&mut out, 40, u32_field(n));
    put32(&mut out, 44, scheme);
    put32(&mut out, 48, u32_field(dfd_off));
    put32(&mut out, 52, u32_field(dfd.len()));
    put32(&mut out, 56, if kvd.is_empty() { 0 } else { u32_field(kvd_off) });
    put32(&mut out, 60, u32_field(kvd.len()));
    put64(&mut out, 64, sgd_off as u64);
    put64(&mut out, 72, sgd.len() as u64);

    for li in 0..n {
        let at = HEADER_LEN + LEVEL_ENTRY_LEN * li;
        put64(&mut out, at, offsets[li] as u64);
        put64(&mut out, at + 8, payloads[li].len() as u64);
        // BasisLZ has no uncompressed form to give the length of.
        let raw = if lz.is_some() { 0 } else { tex.levels[li].data.len() };
        put64(&mut out, at + 16, raw as u64);
    }
    out[dfd_off..dfd_off + dfd.len()].copy_from_slice(&dfd);
    out[kvd_off..kvd_off + kvd.len()].copy_from_slice(&kvd);
    out[sgd_off..sgd_off + sgd.len()].copy_from_slice(sgd);
    for li in 0..n {
        out[offsets[li]..offsets[li] + payloads[li].len()].copy_from_slice(&payloads[li]);
    }
    Ok(out)
}

/// An ETC1S texture as KTX2 stores it.
struct BasisLz {
    alpha: bool,
    /// The supercompression global data.
    global: Vec<u8>,
    levels: Vec<Vec<u8>>,
}

fn pack_basis_lz(tex: &EncodedTexture) -> Result<BasisLz> {
    let levels: Vec<(usize, usize, &[u8])> = tex
        .levels
        .iter()
        .map(|l| {
            let (nx, ny) = tex.format.blocks_xy(l.width, l.height);
            (nx as usize, ny as usize, &l.data[..])
        })
        .collect();
    for (li, (nx, ny, data)) in levels.iter().enumerate() {
        ensure!(
            data.len() == nx * ny * 16,
            Invalid,
            "level {li} has {} bytes",
            data.len()
        );
    }
    let (mut planes, alpha) = crate::etc1s::planes(&levels, tex.is_xy()).context("a block is not ETC1S")?;
    let has_alpha = alpha.is_some();
    planes.extend(alpha.into_iter().flatten());
    let p = crate::etc1s::codec::pack(&planes).with_context(|| {
        format!(
            "more than {} different ETC1S endpoints or selectors",
            crate::etc1s::codec::MAX_CODES
        )
    })?;
    let mut global = Vec::new();
    for count in [p.endpoint_count, p.selector_count] {
        global.extend_from_slice(&u16::try_from(count).expect("codebooks are small").to_le_bytes());
    }
    // The last: extendedByteLength.
    for len in [p.endpoints.len(), p.selectors.len(), p.tables.len(), 0] {
        global.extend_from_slice(&u32_field(len).to_le_bytes());
    }
    let n = levels.len();
    let mut out = Vec::with_capacity(n);
    for li in 0..n {
        let color = &p.slices[li][..];
        let alpha: &[u8] = if has_alpha { &p.slices[n + li] } else { &[] };
        let alpha_off = if has_alpha { color.len() } else { 0 };
        // imageFlags, then each slice's offset in the level and length.
        for v in [0, 0, color.len(), alpha_off, alpha.len()] {
            global.extend_from_slice(&u32_field(v).to_le_bytes());
        }
        out.push([color, alpha].concat());
    }
    for part in [&p.endpoints, &p.selectors, &p.tables] {
        global.extend_from_slice(part);
    }
    Ok(BasisLz {
        alpha: has_alpha,
        global,
        levels: out,
    })
}

/// `data[off..off + len]`, if it is all there.
fn part(data: &[u8], off: u64, len: u64) -> Option<&[u8]> {
    let off = usize::try_from(off).ok()?;
    data.get(off..off.checked_add(usize::try_from(len).ok()?)?)
}

/// Reads the levels of an ETC1S file.
fn read_basis_lz(bytes: &[u8], h: &Header) -> Result<Vec<Level>> {
    ensure!(
        h.layers <= 1 && h.faces == 1,
        Unsupported,
        "ETC1S arrays and cube maps are not supported"
    );
    let global = part(bytes, h.global.0, h.global.1).context("truncated BasisLZ global data")?;
    // The level index, larger per level than the images here, fits the file.
    let n = h.levels.len();
    let images = SGD_HEADER_LEN + SGD_IMAGE_LEN * n;
    ensure!(global.len() >= images, Invalid, "truncated BasisLZ global data");
    let u32_at = |o: usize| u64::from(u32::from_le_bytes(global[o..o + 4].try_into().unwrap()));
    let count = |o: usize| usize::from(u16::from_le_bytes([global[o], global[o + 1]]));
    let mut at = images as u64;
    let mut next = |len: u64| {
        let p = part(global, at, len).context("truncated BasisLZ global data")?;
        at += len;
        Result::Ok(p.to_vec())
    };
    let mut p = crate::etc1s::codec::Packed {
        endpoint_count: count(0),
        selector_count: count(2),
        endpoints: next(u32_at(4))?,
        selectors: next(u32_at(8))?,
        tables: next(u32_at(12))?,
        slices: Vec::new(),
    };
    let mut dims = Vec::with_capacity(2 * n);
    let mut alphas = Vec::new();
    for (li, &(off, len, _)) in h.levels.iter().enumerate() {
        let (width, height) = h.level_size(li);
        let (nx, ny) = Format::Etc1s.blocks_xy(width, height);
        let (nx, ny) = (nx as usize, ny as usize);
        ensure!(
            nx.checked_mul(ny).is_some_and(|b| b <= MAX_LZ_BLOCKS),
            Unsupported,
            "level {li}: {width}x{height} is too large"
        );
        dims.push((nx, ny));
        let d = SGD_HEADER_LEN + SGD_IMAGE_LEN * li;
        ensure!(u32_at(d) & 2 == 0, Unsupported, "ETC1S video is not supported");
        let slice = |o: usize| {
            part(bytes, off, len)
                .and_then(|level| part(level, u32_at(d + o), u32_at(d + o + 4)))
                .map(<[u8]>::to_vec)
                .with_context(|| format!("level {li} out of bounds"))
        };
        p.slices.push(slice(4)?);
        if u32_at(d + 16) > 0 {
            alphas.push(slice(12)?);
        }
    }
    ensure!(
        alphas.is_empty() || alphas.len() == n,
        Invalid,
        "some levels have no alpha"
    );
    if !alphas.is_empty() {
        dims.extend_from_within(..);
        p.slices.append(&mut alphas);
    }
    let planes = crate::etc1s::codec::unpack(&p, &dims).context("malformed BasisLZ data")?;
    Ok((0..n)
        .map(|li| {
            let (width, height) = h.level_size(li);
            let color = &planes[li].blocks;
            let alpha = planes.get(n + li).map(|p| &p.blocks);
            let mut data = Vec::with_capacity(color.len() * 16);
            for (i, &c) in color.iter().enumerate() {
                let a = alpha.map_or(crate::etc1s::OPAQUE, |a| a[i]);
                data.extend_from_slice(&crate::etc1s::block_bytes(c, a));
            }
            Level { width, height, data }
        })
        .collect())
}

/// What a file says about itself ([`read_header`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Header {
    pub vk_format: u32,
    pub width: u32,
    pub height: u32,
    pub level_count: u32,
    /// Array layers (0 for a texture that is not an array) and faces (6 for a cube map).
    pub layers: u32,
    pub faces: u32,
    pub scheme: u32,
    /// Supercompression global data: byte offset and length.
    pub global: (u64, u64),
    /// The data format descriptor's color model and transfer function (0 and 0 without one).
    pub color_model: u8,
    pub transfer: u8,
    /// How many samples the descriptor has, and the channel of the first (0 without one).
    pub samples: u32,
    pub channel: u8,
    /// (byte offset, byte length, uncompressed length) per level.
    pub levels: Vec<(u64, u64, u64)>,
    pub key_values: Vec<(String, String)>,
}

impl Header {
    /// The texture's format and whether it is sRGB, if mipple reads it.
    pub fn format(&self) -> Option<(Format, bool)> {
        // KHR_DF_TRANSFER_SRGB.
        let srgb = self.transfer == 2;
        match (self.vk_format, self.color_model) {
            (0, MODEL_UASTC) => Some((Format::Uastc, srgb)),
            (0, MODEL_ETC1S) => Some((Format::Etc1s, srgb)),
            (vk, _) => Format::from_vk(vk),
        }
    }

    /// Whether this is a Basis Universal texture that keeps two separate channels, such as a normal map's X and Y.
    pub fn is_rrrg(&self) -> bool {
        match self.format() {
            Some((Format::Uastc, _)) => self.channel == UASTC_RRRG,
            // Alone, it is one gray channel.
            Some((Format::Etc1s, _)) => self.channel == ETC1S_RRR && self.samples > 1,
            _ => false,
        }
    }

    /// Width and height of level `li`.
    fn level_size(&self, li: usize) -> (u32, u32) {
        let shift = u32::try_from(li).unwrap_or(u32::MAX);
        let size = |v: u32| v.checked_shr(shift).unwrap_or(0).max(1);
        (size(self.width), size(self.height))
    }
}

/// Parses the header, level index, data format descriptor and key/value data.
pub fn read_header(bytes: &[u8]) -> Result<Header> {
    ensure!(
        bytes.len() >= HEADER_LEN && bytes[..12] == IDENTIFIER,
        Invalid,
        "not a KTX2 file"
    );
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let level_count = u32_at(40);
    let n = level_count.max(1) as usize;
    ensure!(
        bytes.len() >= HEADER_LEN + LEVEL_ENTRY_LEN * n,
        Invalid,
        "truncated level index"
    );
    let levels = (0..n)
        .map(|li| {
            let at = HEADER_LEN + LEVEL_ENTRY_LEN * li;
            (u64_at(at), u64_at(at + 8), u64_at(at + 16))
        })
        .collect();
    // The basic descriptor block starts after dfdTotalSize: its vendor, version and size words,
    // then the model, primaries and transfer function.
    let model_at = (u32_at(48) as usize).saturating_add(12);
    let (color_model, transfer) = if u32_at(52) >= 16 {
        bytes
            .get(model_at..model_at.saturating_add(3))
            .map_or((0, 0), |m| (m[0], m[2]))
    } else {
        (0, 0)
    };
    // Samples of 16 bytes follow the block's 24, the channel (and its flags) in the fourth.
    let samples = u32_at(52).saturating_sub(28) / 16;
    let channel = if samples > 0 {
        bytes.get(model_at.saturating_add(19)).map_or(0, |b| b & 15)
    } else {
        0
    };
    let (kvd_off, kvd_len) = (u32_at(56) as usize, u32_at(60) as usize);
    let mut key_values = Vec::new();
    if kvd_len > 0 {
        let kvd = kvd_off
            .checked_add(kvd_len)
            .and_then(|end| bytes.get(kvd_off..end))
            .context("truncated key/value data")?;
        let mut p = 0;
        while p + 4 <= kvd.len() {
            let len = u32::from_le_bytes(kvd[p..p + 4].try_into().unwrap()) as usize;
            let end = (p + 4).saturating_add(len);
            let entry = &kvd[p + 4..end.min(kvd.len())];
            if let Some(z) = entry.iter().position(|&b| b == 0) {
                let key = String::from_utf8_lossy(&entry[..z]).into_owned();
                let val = entry[z + 1..].strip_suffix(&[0]).unwrap_or(&entry[z + 1..]);
                key_values.push((key, String::from_utf8_lossy(val).into_owned()));
            }
            if end >= kvd.len() {
                break;
            }
            p = round_up(end, 4);
        }
    }
    Ok(Header {
        vk_format: u32_at(12),
        width: u32_at(20),
        height: u32_at(24),
        level_count,
        layers: u32_at(32),
        faces: u32_at(36),
        scheme: u32_at(44),
        global: (u64_at(64), u64_at(72)),
        color_model,
        transfer,
        samples,
        channel,
        levels,
        key_values,
    })
}

/// Reads a KTX2 file written by mipple (or any other 2D KTX2 of a [`Format`]).
pub fn read(bytes: &[u8]) -> Result<EncodedTexture> {
    let h = read_header(bytes)?;
    let Some((format, srgb)) = h.format() else {
        bail!(
            Unsupported,
            "unsupported vkFormat {} (data format model {})",
            h.vk_format,
            h.color_model
        );
    };
    let known = match format {
        Format::Etc1s => h.scheme == SCHEME_BASISLZ,
        _ => h.scheme == SCHEME_NONE || h.scheme == SCHEME_ZSTD,
    };
    if !known {
        bail!(
            Unsupported,
            "unsupported supercompression scheme {} for {format}",
            h.scheme
        );
    }
    let prep: Vec<bool> = h
        .key_values
        .iter()
        .find(|(k, _)| k == PREP_KEY)
        .map(|(_, v)| v.chars().map(|c| c == '1').collect())
        .unwrap_or_default();
    let swizzled = |(k, v): &(String, String)| k == "KTXswizzle" && v == NORMAL_SWIZZLE;
    let normal_layout = (h.is_rrrg() || h.key_values.iter().any(swizzled)).then_some(NormalLayout::Xy);
    if format == Format::Etc1s {
        return Ok(EncodedTexture {
            format,
            srgb,
            width: h.width,
            height: h.height,
            levels: read_basis_lz(bytes, &h)?,
            normal_layout,
        });
    }
    let mut levels = Vec::with_capacity(h.levels.len());
    for (li, &(off, len, _)) in h.levels.iter().enumerate() {
        let (width, height) = h.level_size(li);
        let expected = format
            .level_bytes(width, height)
            .with_context(|| format!("level {li}: {width}x{height} is too large"))?;
        let raw = usize::try_from(off)
            .ok()
            .zip(usize::try_from(len).ok())
            .and_then(|(off, len)| bytes.get(off..off.checked_add(len)?))
            .with_context(|| format!("level {li} out of bounds"))?;
        let prepped = prep.get(li).copied().unwrap_or(false);
        let mut data = if h.scheme == SCHEME_ZSTD {
            // At most the level's size (a prepped level inflates to its larger streams), read as a
            // stream so memory follows the actual output, not a size the header claims.
            let cap = if prepped {
                crate::prep::max_len(expected)
            } else {
                expected
            };
            let mut out = Vec::new();
            zstd::stream::read::Decoder::with_buffer(raw)
                .and_then(|d| d.take(cap as u64 + 1).read_to_end(&mut out))
                .ok()
                .with_context(|| format!("level {li}: malformed Zstd data"))?;
            out
        } else {
            raw.to_vec()
        };
        if prepped {
            data =
                crate::prep::inverse(format, &data).with_context(|| format!("level {li}: malformed prep streams"))?;
        }
        ensure!(
            data.len() == expected,
            Invalid,
            "level {li}: {} bytes, expected {expected}",
            data.len()
        );
        levels.push(Level { width, height, data });
    }
    Ok(EncodedTexture {
        format,
        srgb,
        width: h.width,
        height: h.height,
        levels,
        normal_layout,
    })
}
