use super::encode::{encode_block, encode_levels};
use super::*;
use crate::rdo::RdoParams;
use crate::surface::Surface;
use crate::synth;

fn mse(a: &Surface, b: &Surface, channels: std::ops::Range<usize>) -> f64 {
    let n = a.pixels.len() * channels.len();
    let e: i64 = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .flat_map(|(a, b)| channels.clone().map(move |c| (a[c] as i64 - b[c] as i64).pow(2)))
        .sum();
    e as f64 / n as f64
}

fn decoded(raw: &[u8], s: &Surface) -> Surface {
    crate::pipeline::decode_blocks(crate::Format::Etc1s, raw, s.width, s.height, false, false)
}

fn size(raw: &[u8], s: &Surface) -> usize {
    packed_len(&[(s.blocks_x() as usize, s.height.div_ceil(4) as usize, raw)]).unwrap()
}

#[test]
fn blocks_are_etc1() {
    let mut x = 1u32;
    for i in 0..4000u32 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let e = Endpoint {
            rgb: [x >> 27, x >> 20 & 31, x >> 12 & 31].map(|v| v as u8),
            inten: (i % 8) as u8,
        };
        let s = Selectors(x.rotate_left(i % 32) ^ i);
        let raw = to_etc1(e, s);
        assert_eq!(from_etc1(&raw), Some((e, s)));
        // The ETC decoder reads the same colors, which go up with the selector.
        let mut px = [[0u8; 4]; 16];
        crate::etc::decode(&raw, &mut px);
        let colors = e.colors();
        for (k, t) in px.iter().enumerate() {
            assert_eq!([0, 1, 2].map(|c| t[c] as i32), colors[s.get(k)]);
        }
        assert!(colors.windows(2).all(|c| c[0][0] <= c[1][0]));
        let mut out = [[0u8; 4]; 16];
        decode(&block_bytes((e, s), OPAQUE), &mut out);
        assert_eq!(out, px);
    }
    // Two different tables, or a color difference, are ETC1 but not ETC1S.
    assert_eq!(from_etc1(&[0, 0, 0, 0b0010_1010, 0, 0, 0, 0]), None);
    assert_eq!(from_etc1(&[1, 0, 0, 2, 0, 0, 0, 0]), None);
}

/// A lone block comes out about as good as with any base color near its mean, whichever table.
#[test]
fn lone_blocks_are_well_fit() {
    let img = synth::bricks(64);
    for px in img.blocks().iter().step_by(5) {
        let mut out = [[0u8; 4]; 16];
        let error = |a: &Block, b: &Block| -> i32 {
            (0..16)
                .flat_map(|i| (0..3).map(move |c| (i, c)))
                .map(|(i, c)| (a[i][c] as i32 - b[i][c] as i32).pow(2))
                .sum()
        };
        decode(&encode_block(px), &mut out);
        let ours = error(px, &out);
        let mean: [i32; 3] = std::array::from_fn(|c| px.iter().map(|t| t[c] as i32).sum::<i32>() / 16);
        let mut best = i32::MAX;
        for inten in 0..8 {
            for shift in -4..=4 {
                let rgb = mean.map(|v| ((v * 31 + 127) / 255 + shift).clamp(0, 31) as u8);
                let colors = Endpoint { rgb, inten }.colors();
                let e = px
                    .iter()
                    .map(|t| {
                        let d = |c: &[i32; 3]| (0..3).map(|k| (t[k] as i32 - c[k]).pow(2)).sum::<i32>();
                        colors.iter().map(d).min().unwrap()
                    })
                    .sum();
                best = best.min(e);
            }
        }
        assert!(ours as f64 <= best as f64 * 1.15 + 48.0, "{ours} {best}");
    }
}

/// λ trades error for size, at every effort.
#[test]
fn lambda_trades_quality_for_size() {
    for (name, img) in [("bricks", synth::bricks(128)), ("foliage", synth::foliage(128))] {
        let alpha = img.has_alpha();
        for effort in [0, 5, 9] {
            let mut last: Option<(f64, usize)> = None;
            for lambda in [0.5, 4.0, 32.0] {
                let p = RdoParams::with_lambda(lambda);
                let raw = encode_levels(&[&img], alpha, effort, &p).swap_remove(0);
                let (e, n) = (mse(&img, &decoded(&raw, &img), 0..3), size(&raw, &img));
                if let Some((e0, n0)) = last {
                    assert!(n < n0 && e > e0, "{name} e{effort} λ{lambda}: {e0} {n0} -> {e} {n}");
                }
                last = Some((e, n));
            }
        }
    }
}

/// More effort lowers the cost, error and size together.
#[test]
fn effort_pays() {
    let img = synth::bricks(128);
    let p = RdoParams::with_lambda(3.0);
    let cost = |effort: u8| {
        let raw = encode_levels(&[&img], false, effort, &p).swap_remove(0);
        let blocks = (128 / 4 * 128 / 4) as f64;
        mse(&img, &decoded(&raw, &img), 0..3) * 3.0 + 3.0 * size(&raw, &img) as f64 * 8.0 / blocks
    };
    let (low, mid, high) = (cost(0), cost(5), cost(9));
    assert!(mid < low * 1.01 && high < mid * 1.02, "{low} {mid} {high}");
}

/// Alpha survives, opaque textures have none, and flat ones cost next to nothing.
#[test]
fn alpha_and_flat_colors() {
    let img = synth::ui_alpha(64);
    let p = RdoParams::with_lambda(1.0);
    let raw = encode_levels(&[&img], true, 5, &p).swap_remove(0);
    let e = mse(&img, &decoded(&raw, &img), 3..4);
    assert!(e < 60.0, "alpha MSE {e}");

    let mut flat = Surface::new(256, 256);
    flat.pixels.fill([90, 120, 33, 255]);
    let raw = encode_levels(&[&flat], false, 5, &p).swap_remove(0);
    let (_, alpha) = planes(&[(64, 64, &raw)], false).unwrap();
    assert!(alpha.is_none());
    assert!(decoded(&raw, &flat).pixels.iter().all(|p| p[3] == 255));
    assert!(mse(&flat, &decoded(&raw, &flat), 0..3) < 12.0);
    // Nearly all of it is the nine Huffman tables.
    assert!(size(&raw, &flat) < 110, "{}", size(&raw, &flat));
}

/// The same blocks on any number of threads.
#[test]
fn threads_do_not_change_the_output() {
    let img = synth::foliage(96);
    let p = RdoParams::with_lambda(3.0);
    let on = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| encode_levels(&[&img], true, 5, &p))
    };
    assert_eq!(on(1), on(5));
}
