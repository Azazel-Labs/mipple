//! Lossless field-split transform of BC blocks ("prep"): same-kind fields of every block go to their
//! own byte stream, so a downstream LZ compressor sees long runs of similar data instead of endpoints
//! and indices alternating every block (the idea of Oodle's BC7Prep). [`inverse`] restores the exact
//! blocks; it is the step a loader (or a GPU compute pass) runs after decompression.
//!
//! Layout: a header of little-endian `u32` stream lengths, then the streams in order.
//!
//! * BC1: color0 bytes, color1 bytes (each as low-byte plane then high-byte plane), selector bytes.
//! * BC4 / BC5: per channel, endpoint 0 bytes, endpoint 1 bytes, then the 6 index bytes.
//! * BC3: the BC4 streams of the alpha halves, then the BC1 streams of the color halves.
//! * ETC2 RGB, EAC R11 / RG11, ETC2 RGBA8: the BC1, BC4 / BC5 and BC3 splits, which fit their
//!   layouts (four header bytes then four selector bytes; base and multiplier/table bytes then
//!   six index bytes).
//! * BC6H, ASTC, UASTC, ETC1S: no field split yet; one stream of whole blocks.
//! * BC7: mode byte per block (8 = invalid block, stored raw in the escape stream); shape byte
//!   (partition, or rotation + index selection); endpoint channels one per byte (with the p-bit
//!   folded in as the low bit for modes with a p-bit per endpoint); shared p-bits (mode 1); index
//!   bits, bit-packed per block in the block's own order and padded to whole bytes; escape stream.
//!   Fields are byte aligned so equal values line up across blocks; the padding bits are constant
//!   and cost the entropy coder next to nothing.
//!
//! The work is pixelsmelt's ([`pixelsmelt::split`]), which game runtimes can use without the encoder: it has the
//! inverse a loader needs, and reads KTX2 files written this way as ordinary blocks.

use crate::format::Format;
use pixelsmelt::{Block, split};

/// The same format, as pixelsmelt names it.
fn block(format: Format) -> Block {
    match format {
        Format::Bc1 => Block::Bc1,
        Format::Bc3 => Block::Bc3,
        Format::Bc4 => Block::Bc4,
        Format::Bc5 => Block::Bc5,
        Format::Bc6h => Block::Bc6h,
        Format::Bc6hSf16 => Block::Bc6hS,
        Format::Bc7 => Block::Bc7,
        Format::Etc2Rgb => Block::Etc2,
        Format::Etc2Rgba => Block::Etc2A8,
        Format::Etc2RgbA1 => Block::Etc2A1,
        Format::EacR11 => Block::EacR11,
        Format::EacR11Snorm => Block::EacR11S,
        Format::EacRg11 => Block::EacRg11,
        Format::EacRg11Snorm => Block::EacRg11S,
        // One stream of whole 16-byte blocks, as for ASTC (pixelsmelt has no names for these).
        Format::Uastc | Format::Etc1s => Block::Astc(4, 4),
        crate::format::astc!() => {
            let (w, h) = format.block_dims();
            Block::Astc(w as u8, h as u8)
        }
    }
}

/// Splits `raw` blocks of `format` into field streams.
///
/// # Panics
///
/// If `raw` is not whole blocks, or is 2 GiB or more (the stream lengths are 32-bit).
pub fn forward(format: Format, raw: &[u8]) -> Vec<u8> {
    split::split(block(format), raw).expect("whole blocks, under 2 GiB")
}

/// Upper bound on `forward(format, raw).len()` for `raw_len` bytes of blocks (no block expands
/// to more than twice its size: at most 29 stream bytes per 16-byte BC7 block).
pub fn max_len(raw_len: usize) -> usize {
    split::max_len(raw_len)
}

/// Restores the blocks of `forward(format, raw)`; `None` if `data` is malformed.
pub fn inverse(format: Format, data: &[u8]) -> Option<Vec<u8>> {
    // BC7's first stream has a byte per block. The others hold the blocks' own bytes, no more and no fewer, after
    // the streams' lengths.
    let len = match block(format) {
        Block::Bc7 => (u32::from_le_bytes(*data.first_chunk()?) as usize).checked_mul(16)?,
        b => {
            let streams = match b {
                Block::Bc1 | Block::Etc2 | Block::Etc2A1 => 5,
                Block::Bc3 | Block::Etc2A8 => 8,
                Block::Bc4 | Block::EacR11 | Block::EacR11S => 3,
                Block::Bc5 | Block::EacRg11 | Block::EacRg11S => 6,
                _ => 1,
            };
            data.len().checked_sub(4 * streams)?
        }
    };
    // Every block takes at least a byte, so a length that claims more than there is allocates nothing.
    if len / 16 > data.len() {
        return None;
    }
    let mut out = vec![0; len];
    split::join(block(format), data, &mut out).ok()?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(format: Format, raw: &[u8]) {
        let t = forward(format, raw);
        assert_eq!(inverse(format, &t).as_deref(), Some(raw), "{format:?}");
    }

    #[test]
    fn roundtrips_real_and_random_blocks() {
        let surf = crate::synth::foliage(64);
        for &format in Format::ALL {
            for effort in [0u8, 5] {
                let opts = crate::pipeline::EncodeOptions {
                    effort,
                    mips: false,
                    ..crate::pipeline::EncodeOptions::new(format)
                };
                let (tex, _) = crate::pipeline::encode(&surf, &opts);
                roundtrip(format, &tex.levels[0].data);
            }
            // Arbitrary bytes: every BC1/BC4/BC5 pattern is valid; for BC7 they hit every mode,
            // including the invalid one.
            let mut x = 0x2545_F491_4F6C_DD1Du64;
            let raw: Vec<u8> = (0..16 * 512)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect();
            let n = raw.len() / format.block_bytes() * format.block_bytes();
            roundtrip(format, &raw[..n]);
        }
    }

    #[test]
    fn damage_is_refused_not_a_crash() {
        let surf = crate::synth::foliage(32);
        for &format in Format::ALL {
            let mut opts = crate::pipeline::EncodeOptions::new(format);
            opts.effort = 0;
            let (tex, _) = crate::pipeline::encode(&surf, &opts);
            let t = forward(format, &tex.levels[0].data);
            for at in 0..t.len() {
                let mut d = t.clone();
                d[at] ^= 0x5A;
                // Other blocks, or none: only the lengths can tell.
                let _ = inverse(format, &d);
                if at % 16 == 0 {
                    assert_eq!(inverse(format, &t[..at]), None, "{format:?} cut at {at}");
                }
            }
        }
    }

    /// Diagnostic: compressed sizes with and without the transform on Kodak 1-6.
    #[test]
    #[ignore = "diagnostic report; run by hand with --nocapture"]
    fn sizes() {
        for &format in Format::ALL {
            for lambda in [0.0f32, 1.0, 4.0] {
                let (mut z0, mut z1, mut d0, mut d1) = (0usize, 0usize, 0usize, 0usize);
                for k in 1..=6 {
                    let s = crate::surface::Surface::load(std::path::Path::new(&format!(
                        "test-images/kodak/kodim{k:02}.png"
                    )))
                    .unwrap();
                    let mut opts = crate::pipeline::EncodeOptions::new(format);
                    opts.mips = false;
                    opts.rdo = crate::rdo::RdoParams {
                        lambda,
                        ..Default::default()
                    };
                    let (tex, _) = crate::pipeline::encode(&s, &opts);
                    let raw = &tex.levels[0].data;
                    let t = forward(format, raw);
                    z0 += zstd::bulk::compress(raw, 19).unwrap().len();
                    z1 += zstd::bulk::compress(&t, 19).unwrap().len();
                    d0 += crate::bench::deflate_len(raw, 9).unwrap();
                    d1 += crate::bench::deflate_len(&t, 9).unwrap();
                }
                println!(
                    "{format:?} λ={lambda}: zstd {z0} -> {z1} ({:+.2}%), deflate {d0} -> {d1} ({:+.2}%)",
                    (z1 as f64 / z0 as f64 - 1.0) * 100.0,
                    (d1 as f64 / d0 as f64 - 1.0) * 100.0
                );
            }
        }
    }
}
