//! KTX2 output must round-trip through our reader and parse correctly with the independent
//! `ktx2` crate, including a DFD identical to that crate's own generator.

mod common;

use mipple::ktx2::WriteOptions;
use mipple::pipeline::{self, EncodeOptions};
use mipple::{Format, ktx2, synth};

fn encode(format: Format, srgb: bool) -> mipple::EncodedTexture {
    let img = synth::bricks(72); // not a power of two, not a multiple of 16
    let mut opts = EncodeOptions::new(format);
    opts.effort = 0;
    opts.srgb = Some(srgb);
    pipeline::encode(&img, &opts).0
}

#[test]
fn roundtrip_raw_and_zstd() {
    for &format in Format::ALL {
        let tex = encode(format, format.default_srgb());
        assert_eq!(tex.levels.len(), 7); // 72, 36, 18, 9, 4, 2, 1
        for zstd in [None, Some(19)] {
            let bytes = ktx2::write(&tex, &WriteOptions::zstd(zstd)).unwrap();
            let back = ktx2::read(&bytes).unwrap();
            assert_eq!(back, tex, "{format} zstd={zstd:?}");
        }
    }
}

#[test]
fn parses_with_ktx2_crate() {
    for &format in Format::ALL {
        for srgb in [false, true] {
            if srgb && !format.supports_srgb() {
                continue;
            }
            let tex = encode(format, srgb);
            for zstd in [None, Some(3)] {
                let mut wo = WriteOptions::zstd(zstd);
                wo.params = Some("--test".into());
                let bytes = ktx2::write(&tex, &wo).unwrap();
                let r = ::ktx2::Reader::new(&bytes[..]).expect("ktx2 crate rejected our file");
                let h = r.header();
                // Basis Universal has no Vulkan formats: the crate reads 0 as none.
                let vk = Some(format.vk_format(srgb)).filter(|&v| v != 0);
                assert_eq!(h.format.map(|f| f.value()), vk);
                assert_eq!((h.pixel_width, h.pixel_height, h.pixel_depth), (72, 72, 0));
                assert_eq!((h.layer_count, h.face_count, h.level_count), (0, 1, 7));
                assert_eq!(h.type_size, 1);
                let lz = format == Format::Etc1s;
                assert_eq!(h.supercompression_scheme.is_some(), zstd.is_some() || lz);
                if lz {
                    assert_eq!(h.supercompression_scheme, Some(::ktx2::SupercompressionScheme::BasisLZ));
                }
                // The spec stores KTXwriter as a NUL-terminated string; the crate returns it raw.
                let writer = r.writer().map(|s| s.trim_end_matches('\0'));
                assert_eq!(writer, Some(concat!("mipple v", env!("CARGO_PKG_VERSION"))));

                let dfd = r.basic_dfd().expect("basic DFD");
                let want_tf = if srgb {
                    ::ktx2::TransferFunction::SRGB
                } else {
                    ::ktx2::TransferFunction::Linear
                };
                assert_eq!(dfd.transfer_function, Some(want_tf));
                if format == Format::Uastc {
                    assert_eq!(dfd.color_model, Some(::ktx2::ColorModel::UASTC));
                }
                if lz {
                    assert_eq!(dfd.color_model, Some(::ktx2::ColorModel::ETC1S));
                    assert_eq!(dfd.bytes_planes[0], 0);
                    // `roundtrip_raw_and_zstd` reads its levels.
                    continue;
                }
                assert_eq!(
                    dfd.bytes_planes[0],
                    if zstd.is_some() { 0 } else { format.block_bytes() as u8 }
                );

                for (li, level) in r.levels().enumerate() {
                    let data = match zstd {
                        Some(_) => zstd::bulk::decompress(level.data, level.uncompressed_byte_length as usize).unwrap(),
                        None => level.data.to_vec(),
                    };
                    assert_eq!(data, tex.levels[li].data, "{format} level {li}");
                }
            }
        }
    }
}

#[test]
fn dfd_matches_ktx2_crate_generator() {
    // That generator works from the Vulkan format, which Basis Universal lacks.
    for format in Format::ALL.iter().copied().filter(|&f| !f.is_basis()) {
        for srgb in [false, true] {
            if srgb && !format.supports_srgb() {
                continue;
            }
            let vk = ::ktx2::Format::new(format.vk_format(srgb)).unwrap();
            let (basic, type_size) = ::ktx2::dfd::Basic::from_format(vk).unwrap();
            assert_eq!(type_size, 1);
            let ours = ktx2::build_dfd(format, srgb, ktx2::BasisChannels::Rgb, false);
            // ours = dfdTotalSize (4) + block header (8) + basic block body.
            assert_eq!(&ours[12..], &basic.to_vec()[..], "{format} srgb={srgb}");
        }
    }
}

/// UASTC's descriptor is the only place that names it, and it says whether there is alpha.
#[test]
fn uastc_descriptor() {
    for (img, channel) in [(synth::bricks(64), 0u8), (synth::ui_alpha(64), 3)] {
        for srgb in [false, true] {
            let mut opts = EncodeOptions::new(Format::Uastc);
            opts.effort = 0;
            opts.srgb = Some(srgb);
            let tex = pipeline::encode(&img, &opts).0;
            let bytes = ktx2::write(&tex, &WriteOptions::zstd(Some(3))).unwrap();
            let h = ktx2::read_header(&bytes).unwrap();
            assert_eq!((h.vk_format, h.format()), (0, Some((Format::Uastc, srgb))));
            // One sample of 128 bits: its length less one, then its channel.
            let dfd = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
            assert_eq!(bytes[dfd + 28..dfd + 32], [0, 0, 127, channel]);
        }
    }
}

/// ETC1S stores alpha only if there is some, and damaged files are errors or other pictures, never
/// panics.
#[test]
fn etc1s_files() {
    for (img, samples) in [(synth::bricks(64), 1u32), (synth::ui_alpha(64), 2)] {
        for srgb in [false, true] {
            let mut opts = EncodeOptions::new(Format::Etc1s);
            opts.effort = 0;
            opts.srgb = Some(srgb);
            let tex = pipeline::encode(&img, &opts).0;
            let mut wo = WriteOptions::zstd(Some(3));
            wo.prep = ktx2::PrepMode::On;
            let bytes = ktx2::write(&tex, &wo).unwrap();
            assert_eq!(ktx2::read(&bytes).unwrap(), tex);
            let h = ktx2::read_header(&bytes).unwrap();
            assert_eq!((h.vk_format, h.scheme), (0, ktx2::SCHEME_BASISLZ));
            assert_eq!(h.format(), Some((Format::Etc1s, srgb)));
            assert_eq!(h.global.0 % 8, 0);
            let dfd_len = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
            assert_eq!(dfd_len, 4 + 24 + 16 * samples);
            for at in (0..bytes.len()).step_by(7) {
                let mut b = bytes.clone();
                b[at] ^= 0x41;
                let _ = ktx2::read(&b);
                assert!(ktx2::read(&bytes[..at]).is_err());
            }
        }
    }
}

#[test]
fn mip_data_is_stored_smallest_first() {
    let tex = encode(Format::Bc7, true);
    let bytes = ktx2::write(&tex, &WriteOptions::zstd(None)).unwrap();
    let h = ktx2::read_header(&bytes).unwrap();
    for w in h.levels.windows(2) {
        assert!(
            w[1].0 < w[0].0,
            "level offsets must decrease with level index: {:?}",
            h.levels
        );
    }
    // Uncompressed levels are aligned to the block size.
    for (off, _, _) in &h.levels {
        assert_eq!(off % 16, 0);
    }
}

#[test]
fn prep_roundtrips_through_ktx2() {
    let src = mipple::synth::bricks(64);
    // ETC1S comes compressed.
    for format in Format::ALL.iter().copied().filter(|&f| f != Format::Etc1s) {
        let (tex, _) = pipeline::encode(&src, &EncodeOptions::new(format));
        for prep in [ktx2::PrepMode::On, ktx2::PrepMode::Auto] {
            let mut wo = WriteOptions::default();
            wo.prep = prep;
            let bytes = ktx2::write(&tex, &wo).unwrap();
            let back = ktx2::read(&bytes).unwrap();
            assert_eq!(back, tex, "{format:?} {prep:?}");
            let h = ktx2::read_header(&bytes).unwrap();
            let flagged = h.key_values.iter().any(|(k, _)| k == ktx2::PREP_KEY);
            assert!(
                flagged || prep == ktx2::PrepMode::Auto,
                "{format:?}: On must flag levels"
            );
        }
    }
}

/// Crafted headers must come back as errors: no panic, no allocation sized by the header.
#[test]
fn malformed_headers_are_errors() {
    let tex = encode(Format::Bc7, true);
    let put32 = |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |b: &mut Vec<u8>, at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    for zstd in [None, Some(3)] {
        let good = ktx2::write(&tex, &WriteOptions::zstd(zstd)).unwrap();
        let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
        // Level 0 offset near u64::MAX: offset + length wraps.
        let mut b = good.clone();
        put64(&mut b, 80, u64::MAX - 1);
        cases.push(("wrapping level offset", b));
        // A 2^32-1 square texture: its level size overflows and the zstd output would be huge.
        let mut b = good.clone();
        put32(&mut b, 20, u32::MAX);
        put32(&mut b, 24, u32::MAX);
        cases.push(("huge dimensions", b));
        // A huge uncompressed length must not size the output buffer.
        let mut b = good.clone();
        put64(&mut b, 96, u64::MAX);
        cases.push(("huge uncompressed length", b));
        // Key/value data running past the end of the file.
        let mut b = good.clone();
        put32(&mut b, 56, u32::MAX - 2);
        put32(&mut b, 60, 16);
        cases.push(("wrapping key/value range", b));
        for (what, b) in cases {
            if what == "huge uncompressed length" {
                // Ignored by the reader: the level decodes from its own size.
                assert_eq!(ktx2::read(&b).unwrap(), tex, "{what} zstd={zstd:?}");
            } else {
                assert!(ktx2::read(&b).is_err(), "{what} zstd={zstd:?}");
            }
        }
    }
    // A 1x1 texture claiming 40 levels (level indices past 31 must not shift a u32 by 32 or more),
    // each pointing at the same 16-byte block.
    let good = ktx2::write(&tex, &WriteOptions::zstd(None)).unwrap();
    let n = 40;
    let data_at = 80 + 24 * n;
    let mut b = good[..80].to_vec();
    for (at, v) in [(20, 1), (24, 1), (40, n as u32), (44, 0), (56, 0), (60, 0)] {
        put32(&mut b, at, v);
    }
    for _ in 0..n {
        for v in [data_at as u64, 16, 16] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b.extend_from_slice(&[0u8; 16]);
    let back = ktx2::read(&b).unwrap();
    assert_eq!(back.levels.len(), n);
}
