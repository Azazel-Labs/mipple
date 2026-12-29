//! Source images of any kind pixelsmelt reads, as the pixels the encoders take.

use crate::error::{Error, Result, ensure};
use pixelsmelt::{Channels, Format, Image, Keep, Loader, Sample};
use std::path::Path;

/// Reads the first picture of a file, at its largest size.
pub fn open(path: &Path) -> Result<Image> {
    flat(loader().open(path).map_err(Error::from_other)?)
}

/// [`open`] for a file in memory. Its name says which kind it is for TGA, which has nothing else to tell it by.
pub fn read(bytes: &[u8], name: &str) -> Result<Image> {
    flat(loader().read(bytes, name).map_err(Error::from_other)?)
}

fn loader() -> Loader {
    Loader::new().keep(Keep::FIRST)
}

/// An encoder must not quietly take part of a picture, which pixelsmelt gives of a damaged file.
fn flat(image: Image) -> Result<Image> {
    ensure!(image.is_whole(), Invalid, "the file is damaged or cut short");
    ensure!(
        image.shape().depth == 1,
        Unsupported,
        "it's a volume, not a flat picture"
    );
    // Compressed textures are read too, as the pixels they decode to.
    Ok(image.decompress())
}

fn sample(image: &Image) -> Option<Sample> {
    match image.format() {
        Format::Plain(_, sample) => Some(sample),
        Format::Block(_) => None,
    }
}

/// RGBA8 texels. Values are only rescaled: floats are clamped to 0-1, without an sRGB curve.
pub fn rgba8(image: Image) -> Result<Vec<[u8; 4]>> {
    let opaque = !image.info().has_alpha();
    let float = sample(&image).is_some_and(Sample::is_float);
    let image = if float {
        image.convert(Format::RGBA8).map_err(Error::from_other)?
    } else {
        image.to_rgba8()
    };
    let mut texels: Vec<[u8; 4]> = image.data().as_chunks().0.to_vec();
    // Also where the file has an alpha channel but doesn't use it, such as a TGA whose alpha is 0 everywhere.
    if opaque {
        for t in &mut texels {
            t[3] = 255;
        }
    }
    Ok(texels)
}

/// What [`rgb32f`]'s values were in the file.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Values {
    /// Floats, as they were.
    Float,
    /// 8- or 16-bit fractions of 0-1.
    Unorm,
    /// 8- or 16-bit fractions of -1 to 1.
    Snorm,
}

/// RGB float texels.
pub fn rgb32f(image: Image) -> Result<(Vec<[f32; 3]>, Values)> {
    let values = match sample(&image) {
        Some(s) if s.is_float() => Values::Float,
        Some(Sample::S8 | Sample::S16) => Values::Snorm,
        _ => Values::Unorm,
    };
    let image = image
        .convert(Format::Plain(Channels::Rgb, Sample::F32))
        .map_err(Error::from_other)?;
    let floats = image.data().as_chunks().0.iter().map(|b| f32::from_ne_bytes(*b));
    let floats: Vec<f32> = floats.collect();
    Ok((floats.as_chunks().0.to_vec(), values))
}

#[cfg(test)]
mod tests {
    use crate::Surface;
    use crate::hdr::HdrSurface;
    use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, Rgba};
    use std::io::Cursor;

    fn file(img: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn noise(alpha: Option<u8>) -> DynamicImage {
        let texel = |x: u32, y: u32| {
            let v = (x * 7919 + y * 104_729).to_le_bytes();
            Rgba([v[0], v[1], v[2], alpha.unwrap_or(v[0] ^ 0x55)])
        };
        DynamicImage::ImageRgba8(ImageBuffer::from_fn(37, 21, texel))
    }

    #[test]
    fn files_give_the_texels_written() {
        let img = noise(None);
        let want = img.to_rgba8();
        for (format, name) in [(ImageFormat::Png, "a.png"), (ImageFormat::Tga, "a.tga")] {
            let s = Surface::read(&file(&img, format), name).unwrap();
            assert_eq!((s.width, s.height), (37, 21));
            assert_eq!(s.pixels.as_flattened(), want.as_raw(), "{name}");
        }
    }

    #[test]
    fn sixteen_bits_round_to_the_nearest_eight() {
        let img = ImageBuffer::from_fn(256, 256, |x, y| Luma([(y * 256 + x) as u16]));
        let s = Surface::read(&file(&img.into(), ImageFormat::Png), "").unwrap();
        for (v, t) in s.pixels.iter().enumerate() {
            let w = ((v + 128) / 257) as u8;
            assert_eq!(*t, [w, w, w, 255], "{v}");
        }
    }

    #[test]
    fn unused_tga_alpha_is_opaque() {
        let s = Surface::read(&file(&noise(Some(0)), ImageFormat::Tga), "a.tga").unwrap();
        assert!(s.pixels.iter().all(|t| t[3] == 255));
        // A PNG's alpha means what it says.
        let s = Surface::read(&file(&noise(Some(0)), ImageFormat::Png), "a.png").unwrap();
        assert!(s.pixels.iter().all(|t| t[3] == 0));
    }

    #[test]
    fn damaged_files_are_refused() {
        let png = file(&noise(None), ImageFormat::Png);
        assert!(Surface::read(&png[..png.len() / 2], "a.png").is_err());
        let pfm = [b"PF\n2 2\n-1.0\n".as_slice(), &[0; 47]].concat();
        assert!(crate::hdr::read_pfm(&pfm).is_err());
        assert!(crate::hdr::read_pfm(&png).is_err());
    }

    #[test]
    fn floats_come_as_stored() {
        let values = [-1.5f32, 0.0, 1e-3, 7.25, 65_504.0, -0.25];
        let mut pfm = b"PF\n1 2\n-1.0\n".to_vec();
        pfm.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let s: HdrSurface = crate::hdr::read_pfm(&pfm).unwrap();
        // Rows go from the bottom up.
        assert_eq!(s.pixels, [[7.25, 65_504.0, -0.25], [-1.5, 0.0, 1e-3]]);
    }
}
