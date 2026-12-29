//! Output format dispatch.

use crate::error::Context;
use crate::surface::Block;
use crate::{bc1, bc3, bc4, bc6h, bc7, eac, etc, etc1s, uastc};

/// What [`Format::encode_block`] and [`Format::decode_block`] panic with for ASTC.
const NOT_4X4: &str = "ASTC blocks are not 4x4 texels: encode whole surfaces (pipeline::encode, \
                        astc::encode::encode_surface) and decode with pipeline::decode_blocks";

/// When to start BC7 from blocks that compress well rather than from the closest ones ([`crate::EncodeOptions::entropy`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[non_exhaustive]
pub enum EntropyMode {
    /// Never: the base encoder minimizes error only.
    Off,
    /// Always, even without RDO.
    On,
    /// Only at λ ≥ [`EntropyMode::AUTO_MIN_LAMBDA`], where it wins (see `docs/BENCHMARKS.md`).
    #[default]
    Auto,
}

impl EntropyMode {
    /// `Auto` turns entropy reduction on from this λ up. Below it (high quality targets) plain
    /// base encoding + RDO reaches a given PSNR in fewer bytes; above it entropy reduction does.
    /// The curves cross around 43–44 dB on Kodak and 42.5 dB on the synthetic set.
    pub const AUTO_MIN_LAMBDA: f32 = 1.0;

    /// Whether to reduce entropy for an encode with this RDO λ.
    #[doc(hidden)]
    pub fn resolve(self, lambda: f32) -> bool {
        match self {
            EntropyMode::Off => false,
            EntropyMode::On => true,
            EntropyMode::Auto => lambda >= Self::AUTO_MIN_LAMBDA,
        }
    }
}

/// Highest effort level.
pub const MAX_EFFORT: u8 = 9;
/// Effort used when none is given: the balanced setting.
pub const DEFAULT_EFFORT: u8 = 5;

/// The four-level search of the full BC7 encoders (0 fastest, 3 best) used for an effort
/// level, until those formats get finer tiers.
#[doc(hidden)]
pub fn search_level(effort: u8) -> u8 {
    [0, 0, 0, 1, 1, 1, 2, 2, 2, 3][effort.min(MAX_EFFORT) as usize]
}

/// Per-block encoder settings.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOpts {
    /// 0..=[`MAX_EFFORT`], higher is slower and better. Each format maps it to its own search
    /// (see [`search_level`], [`crate::bc4`]).
    pub effort: u8,
    /// Bias the base encoder toward low-entropy blocks that LZ back ends compress well
    /// (bc7enc's `-e`). BC7 only; trades some PSNR for size. See [`crate::bc7::encode`].
    pub reduce_entropy: bool,
    /// The decode mode to encode for: ASTC decodes differently in sRGB and linear (UNORM) mode,
    /// so its encoder needs to know which one the texture will be read with. Other formats ignore
    /// it.
    pub srgb: bool,
    /// ASTC only: encode gray blocks (red = green = blue) as luminance+alpha, CEM 4 and 5: a
    /// normal map stored as `rrrg` (X in red, green and blue, Y in alpha; also UASTC and ETC1S; see
    /// [`crate::pipeline::NormalLayout::Xy`]). Other formats ignore it.
    pub luma_alpha: bool,
}

impl BlockOpts {
    /// These options with `effort` replaced by its [`search_level`] (what the scalar and batch BC7
    /// encoders take).
    pub fn searched(self) -> Self {
        Self {
            effort: search_level(self.effort),
            ..self
        }
    }
}

impl From<u8> for BlockOpts {
    fn from(effort: u8) -> Self {
        Self {
            effort,
            reduce_entropy: false,
            srgb: false,
            luma_alpha: false,
        }
    }
}

/// GPU block formats mipple can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Format {
    /// 4 bpp RGB (opaque albedo, bulk color).
    Bc1,
    /// 8 bpp RGBA with smooth alpha (BC1 color plus a BC4 alpha channel).
    Bc3,
    /// 4 bpp single channel (roughness, AO, masks, height).
    Bc4,
    /// 8 bpp two channels (tangent-space normals).
    Bc5,
    /// 8 bpp HDR RGB, unsigned half floats (BC6H_UF16: skies, lightmaps, emissive).
    Bc6h,
    /// 8 bpp HDR RGB, signed half floats (BC6H_SF16: vector fields, signed lighting terms). From
    /// 8-bit sources, `u` is stored as `(2u - 255) / 255`.
    #[cfg_attr(feature = "cli", value(name = "bc6h-sf16"))]
    Bc6hSf16,
    /// 8 bpp RGB/RGBA, highest quality.
    Bc7,
    /// 4 bpp RGB for mobile (OpenGL ES 3 / Vulkan baseline): ETC1 modes plus T, H and planar.
    Etc2Rgb,
    /// 8 bpp RGBA for mobile: an EAC alpha block plus ETC2 RGB (the BC3 analogue).
    Etc2Rgba,
    /// 4 bpp RGB with 1-bit alpha for mobile (punch-through: cutouts, foliage, the BC1A
    /// analogue). Texels below alpha 128 decode transparent black.
    #[cfg_attr(feature = "cli", value(name = "etc2-rgb-a1"))]
    Etc2RgbA1,
    /// 4 bpp single channel for mobile, 11-bit (the BC4 analogue).
    EacR11,
    /// 8 bpp two channels for mobile, 11-bit (the BC5 analogue: normals).
    EacRg11,
    /// [`Format::EacR11`] signed (`R11_SNORM`): 8-bit `u` stored as `(2u - 255) / 255`.
    EacR11Snorm,
    /// [`Format::EacRg11`] signed (`R11G11_SNORM`, tangent-space normals): 8-bit `u` stored as
    /// `(2u - 255) / 255`.
    EacRg11Snorm,
    /// ASTC LDR with a 4x4 footprint: 8 bpp RGB/RGBA (mobile and Apple GPUs; the BC7 analogue).
    #[cfg_attr(feature = "cli", value(name = "astc-4x4"))]
    Astc4x4,
    /// ASTC LDR with a 5x4 footprint: 6.4 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-5x4"))]
    Astc5x4,
    /// ASTC LDR with a 5x5 footprint: 5.12 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-5x5"))]
    Astc5x5,
    /// ASTC LDR with a 6x5 footprint: 4.27 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-6x5"))]
    Astc6x5,
    /// ASTC LDR with a 6x6 footprint: 3.56 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-6x6"))]
    Astc6x6,
    /// ASTC LDR with a 8x5 footprint: 3.2 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-8x5"))]
    Astc8x5,
    /// ASTC LDR with a 8x6 footprint: 2.67 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-8x6"))]
    Astc8x6,
    /// ASTC LDR with a 8x8 footprint: 2 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-8x8"))]
    Astc8x8,
    /// ASTC LDR with a 10x5 footprint: 2.56 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-10x5"))]
    Astc10x5,
    /// ASTC LDR with a 10x6 footprint: 2.13 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-10x6"))]
    Astc10x6,
    /// ASTC LDR with a 10x8 footprint: 1.6 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-10x8"))]
    Astc10x8,
    /// ASTC LDR with a 10x10 footprint: 1.28 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-10x10"))]
    Astc10x10,
    /// ASTC LDR with a 12x10 footprint: 1.07 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-12x10"))]
    Astc12x10,
    /// ASTC LDR with a 12x12 footprint: 0.89 bpp RGB/RGBA.
    #[cfg_attr(feature = "cli", value(name = "astc-12x12"))]
    Astc12x12,
    /// UASTC LDR 4x4: 8 bpp RGB/RGBA that a Basis Universal loader transcodes to ASTC, BC7, ETC2,
    /// BC1/BC3 and others ([`crate::uastc`]). KTX2 only.
    Uastc,
    /// ETC1S: RGB/RGBA at about 1 bpp or less in the file (BasisLZ), that a Basis Universal loader
    /// transcodes to a 4 or 8 bpp format of the GPU's ([`crate::etc1s`]). λ sets its size. KTX2
    /// only.
    Etc1s,
}

/// Matches every ASTC [`Format`] (each 2D LDR footprint).
macro_rules! astc {
    () => {
        $crate::format::Format::Astc4x4
            | $crate::format::Format::Astc5x4
            | $crate::format::Format::Astc5x5
            | $crate::format::Format::Astc6x5
            | $crate::format::Format::Astc6x6
            | $crate::format::Format::Astc8x5
            | $crate::format::Format::Astc8x6
            | $crate::format::Format::Astc8x8
            | $crate::format::Format::Astc10x5
            | $crate::format::Format::Astc10x6
            | $crate::format::Format::Astc10x8
            | $crate::format::Format::Astc10x10
            | $crate::format::Format::Astc12x10
            | $crate::format::Format::Astc12x12
    };
}
pub(crate) use astc;

impl Format {
    /// Every format.
    pub const ALL: &[Format] = &[
        Format::Bc1,
        Format::Bc3,
        Format::Bc4,
        Format::Bc5,
        Format::Bc6h,
        Format::Bc6hSf16,
        Format::Bc7,
        Format::Etc2Rgb,
        Format::Etc2Rgba,
        Format::Etc2RgbA1,
        Format::EacR11,
        Format::EacRg11,
        Format::EacR11Snorm,
        Format::EacRg11Snorm,
        Format::Astc4x4,
        Format::Astc5x4,
        Format::Astc5x5,
        Format::Astc6x5,
        Format::Astc6x6,
        Format::Astc8x5,
        Format::Astc8x6,
        Format::Astc8x8,
        Format::Astc10x5,
        Format::Astc10x6,
        Format::Astc10x8,
        Format::Astc10x10,
        Format::Astc12x10,
        Format::Astc12x12,
        Format::Uastc,
        Format::Etc1s,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Format::Bc1 => "bc1",
            Format::Bc3 => "bc3",
            Format::Bc4 => "bc4",
            Format::Bc5 => "bc5",
            Format::Bc6h => "bc6h",
            Format::Bc6hSf16 => "bc6h-sf16",
            Format::Bc7 => "bc7",
            Format::Etc2Rgb => "etc2-rgb",
            Format::Etc2Rgba => "etc2-rgba",
            Format::Etc2RgbA1 => "etc2-rgb-a1",
            Format::EacR11 => "eac-r11",
            Format::EacRg11 => "eac-rg11",
            Format::EacR11Snorm => "eac-r11-snorm",
            Format::EacRg11Snorm => "eac-rg11-snorm",
            Format::Astc4x4 => "astc-4x4",
            Format::Astc5x4 => "astc-5x4",
            Format::Astc5x5 => "astc-5x5",
            Format::Astc6x5 => "astc-6x5",
            Format::Astc6x6 => "astc-6x6",
            Format::Astc8x5 => "astc-8x5",
            Format::Astc8x6 => "astc-8x6",
            Format::Astc8x8 => "astc-8x8",
            Format::Astc10x5 => "astc-10x5",
            Format::Astc10x6 => "astc-10x6",
            Format::Astc10x8 => "astc-10x8",
            Format::Astc10x10 => "astc-10x10",
            Format::Astc12x10 => "astc-12x10",
            Format::Astc12x12 => "astc-12x12",
            Format::Uastc => "uastc",
            Format::Etc1s => "etc1s",
        }
    }

    /// Whether this is an ETC2 or EAC format (mobile; no DDS container, no GPU encoder).
    pub fn is_etc(self) -> bool {
        matches!(
            self,
            Format::Etc2Rgb
                | Format::Etc2Rgba
                | Format::Etc2RgbA1
                | Format::EacR11
                | Format::EacRg11
                | Format::EacR11Snorm
                | Format::EacRg11Snorm
        )
    }

    /// Whether the format stores signed values (8-bit `u` as `(2u - 255) / 255`).
    pub fn is_signed(self) -> bool {
        matches!(self, Format::EacR11Snorm | Format::EacRg11Snorm | Format::Bc6hSf16)
    }

    /// Whether this is BC6H, unsigned or signed (half floats: HDR sources go through
    /// [`crate::pipeline::encode_hdr`]).
    pub fn is_bc6h(self) -> bool {
        matches!(self, Format::Bc6h | Format::Bc6hSf16)
    }

    /// Whether this is an ASTC format. Its blocks cover [`Format::block_dims`] texels, which is
    /// not 4x4 in general, so it is encoded and decoded a surface at a time: the 4x4 [`Block`]
    /// paths ([`Format::encode_block`], [`Format::decode_block`], the RDO pass) panic for it.
    pub fn is_astc(self) -> bool {
        matches!(self, astc!())
    }

    /// Whether this is a Basis Universal format, which no GPU reads: a loader transcodes it.
    pub fn is_basis(self) -> bool {
        matches!(self, Format::Uastc | Format::Etc1s)
    }

    /// Texels across and down one block: 4x4, or the ASTC footprint.
    pub fn block_dims(self) -> (u32, u32) {
        match self {
            Format::Astc5x4 => (5, 4),
            Format::Astc5x5 => (5, 5),
            Format::Astc6x5 => (6, 5),
            Format::Astc6x6 => (6, 6),
            Format::Astc8x5 => (8, 5),
            Format::Astc8x6 => (8, 6),
            Format::Astc8x8 => (8, 8),
            Format::Astc10x5 => (10, 5),
            Format::Astc10x6 => (10, 6),
            Format::Astc10x8 => (10, 8),
            Format::Astc10x10 => (10, 10),
            Format::Astc12x10 => (12, 10),
            Format::Astc12x12 => (12, 12),
            _ => (4, 4),
        }
    }

    /// Bytes per block (of [`Format::block_dims`] texels).
    pub fn block_bytes(self) -> usize {
        match self {
            Format::Bc1 | Format::Bc4 | Format::Etc2Rgb | Format::Etc2RgbA1 | Format::EacR11 | Format::EacR11Snorm => 8,
            Format::Bc3
            | Format::Bc5
            | Format::Bc6h
            | Format::Bc6hSf16
            | Format::Bc7
            | Format::Etc2Rgba
            | Format::EacRg11
            | Format::EacRg11Snorm => 16,
            astc!() | Format::Uastc | Format::Etc1s => 16,
        }
    }

    /// Blocks across and down a `width`×`height` level.
    pub fn blocks_xy(self, width: u32, height: u32) -> (u32, u32) {
        let (bw, bh) = self.block_dims();
        (width.div_ceil(bw), height.div_ceil(bh))
    }

    /// Bytes of a `width`×`height` level, or `None` when that overflows `usize` (the KTX2 and DDS
    /// readers take sizes from untrusted headers).
    pub fn level_bytes(self, width: u32, height: u32) -> Option<usize> {
        let (nx, ny) = self.blocks_xy(width, height);
        let nx = usize::try_from(nx).ok()?;
        let ny = usize::try_from(ny).ok()?;
        nx.checked_mul(ny)?.checked_mul(self.block_bytes())
    }

    /// Whether color data in this format is normally stored sRGB-encoded.
    pub fn default_srgb(self) -> bool {
        self.supports_srgb()
    }

    /// Whether the format has an sRGB variant at all.
    pub fn supports_srgb(self) -> bool {
        matches!(
            self,
            Format::Bc1 | Format::Bc3 | Format::Bc7 | Format::Etc2Rgb | Format::Etc2Rgba | Format::Etc2RgbA1
        ) || self.is_basis()
            || self.is_astc()
    }

    /// Vulkan `VkFormat` value, as stored in a KTX2 header.
    pub fn vk_format(self, srgb: bool) -> u32 {
        match (self, srgb) {
            (Format::Bc1, false) => 131,       // VK_FORMAT_BC1_RGB_UNORM_BLOCK
            (Format::Bc1, true) => 132,        // VK_FORMAT_BC1_RGB_SRGB_BLOCK
            (Format::Bc3, false) => 137,       // VK_FORMAT_BC3_UNORM_BLOCK
            (Format::Bc3, true) => 138,        // VK_FORMAT_BC3_SRGB_BLOCK
            (Format::Bc4, _) => 139,           // VK_FORMAT_BC4_UNORM_BLOCK
            (Format::Bc5, _) => 141,           // VK_FORMAT_BC5_UNORM_BLOCK
            (Format::Bc6h, _) => 143,          // VK_FORMAT_BC6H_UFLOAT_BLOCK
            (Format::Bc6hSf16, _) => 144,      // VK_FORMAT_BC6H_SFLOAT_BLOCK
            (Format::Bc7, false) => 145,       // VK_FORMAT_BC7_UNORM_BLOCK
            (Format::Bc7, true) => 146,        // VK_FORMAT_BC7_SRGB_BLOCK
            (Format::Etc2Rgb, false) => 147,   // VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK
            (Format::Etc2Rgb, true) => 148,    // VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK
            (Format::Etc2RgbA1, false) => 149, // VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK
            (Format::Etc2RgbA1, true) => 150,  // VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK
            (Format::Etc2Rgba, false) => 151,  // VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK
            (Format::Etc2Rgba, true) => 152,   // VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
            (Format::EacR11, _) => 153,        // VK_FORMAT_EAC_R11_UNORM_BLOCK
            (Format::EacRg11, _) => 155,       // VK_FORMAT_EAC_R11G11_UNORM_BLOCK
            (Format::EacR11Snorm, _) => 154,   // VK_FORMAT_EAC_R11_SNORM_BLOCK
            (Format::EacRg11Snorm, _) => 156,  // VK_FORMAT_EAC_R11G11_SNORM_BLOCK
            (Format::Astc4x4, false) => 157,   // VK_FORMAT_ASTC_4x4_UNORM_BLOCK
            (Format::Astc4x4, true) => 158,    // VK_FORMAT_ASTC_4x4_SRGB_BLOCK
            (Format::Astc5x4, false) => 159,   // VK_FORMAT_ASTC_5x4_UNORM_BLOCK
            (Format::Astc5x4, true) => 160,    // VK_FORMAT_ASTC_5x4_SRGB_BLOCK
            (Format::Astc5x5, false) => 161,   // VK_FORMAT_ASTC_5x5_UNORM_BLOCK
            (Format::Astc5x5, true) => 162,    // VK_FORMAT_ASTC_5x5_SRGB_BLOCK
            (Format::Astc6x5, false) => 163,   // VK_FORMAT_ASTC_6x5_UNORM_BLOCK
            (Format::Astc6x5, true) => 164,    // VK_FORMAT_ASTC_6x5_SRGB_BLOCK
            (Format::Astc6x6, false) => 165,   // VK_FORMAT_ASTC_6x6_UNORM_BLOCK
            (Format::Astc6x6, true) => 166,    // VK_FORMAT_ASTC_6x6_SRGB_BLOCK
            (Format::Astc8x5, false) => 167,   // VK_FORMAT_ASTC_8x5_UNORM_BLOCK
            (Format::Astc8x5, true) => 168,    // VK_FORMAT_ASTC_8x5_SRGB_BLOCK
            (Format::Astc8x6, false) => 169,   // VK_FORMAT_ASTC_8x6_UNORM_BLOCK
            (Format::Astc8x6, true) => 170,    // VK_FORMAT_ASTC_8x6_SRGB_BLOCK
            (Format::Astc8x8, false) => 171,   // VK_FORMAT_ASTC_8x8_UNORM_BLOCK
            (Format::Astc8x8, true) => 172,    // VK_FORMAT_ASTC_8x8_SRGB_BLOCK
            (Format::Astc10x5, false) => 173,  // VK_FORMAT_ASTC_10x5_UNORM_BLOCK
            (Format::Astc10x5, true) => 174,   // VK_FORMAT_ASTC_10x5_SRGB_BLOCK
            (Format::Astc10x6, false) => 175,  // VK_FORMAT_ASTC_10x6_UNORM_BLOCK
            (Format::Astc10x6, true) => 176,   // VK_FORMAT_ASTC_10x6_SRGB_BLOCK
            (Format::Astc10x8, false) => 177,  // VK_FORMAT_ASTC_10x8_UNORM_BLOCK
            (Format::Astc10x8, true) => 178,   // VK_FORMAT_ASTC_10x8_SRGB_BLOCK
            (Format::Astc10x10, false) => 179, // VK_FORMAT_ASTC_10x10_UNORM_BLOCK
            (Format::Astc10x10, true) => 180,  // VK_FORMAT_ASTC_10x10_SRGB_BLOCK
            (Format::Astc12x10, false) => 181, // VK_FORMAT_ASTC_12x10_UNORM_BLOCK
            (Format::Astc12x10, true) => 182,  // VK_FORMAT_ASTC_12x10_SRGB_BLOCK
            (Format::Astc12x12, false) => 183, // VK_FORMAT_ASTC_12x12_UNORM_BLOCK
            (Format::Astc12x12, true) => 184,  // VK_FORMAT_ASTC_12x12_SRGB_BLOCK
            // VK_FORMAT_UNDEFINED: only the data format descriptor names it.
            (Format::Uastc | Format::Etc1s, _) => 0,
        }
    }

    /// Inverse of [`Format::vk_format`].
    pub fn from_vk(vk: u32) -> Option<(Format, bool)> {
        Some(match vk {
            131 => (Format::Bc1, false),
            132 => (Format::Bc1, true),
            137 => (Format::Bc3, false),
            138 => (Format::Bc3, true),
            139 => (Format::Bc4, false),
            141 => (Format::Bc5, false),
            143 => (Format::Bc6h, false),
            144 => (Format::Bc6hSf16, false),
            145 => (Format::Bc7, false),
            146 => (Format::Bc7, true),
            147 => (Format::Etc2Rgb, false),
            148 => (Format::Etc2Rgb, true),
            149 => (Format::Etc2RgbA1, false),
            150 => (Format::Etc2RgbA1, true),
            151 => (Format::Etc2Rgba, false),
            152 => (Format::Etc2Rgba, true),
            153 => (Format::EacR11, false),
            154 => (Format::EacR11Snorm, false),
            155 => (Format::EacRg11, false),
            156 => (Format::EacRg11Snorm, false),
            157 => (Format::Astc4x4, false),
            158 => (Format::Astc4x4, true),
            159 => (Format::Astc5x4, false),
            160 => (Format::Astc5x4, true),
            161 => (Format::Astc5x5, false),
            162 => (Format::Astc5x5, true),
            163 => (Format::Astc6x5, false),
            164 => (Format::Astc6x5, true),
            165 => (Format::Astc6x6, false),
            166 => (Format::Astc6x6, true),
            167 => (Format::Astc8x5, false),
            168 => (Format::Astc8x5, true),
            169 => (Format::Astc8x6, false),
            170 => (Format::Astc8x6, true),
            171 => (Format::Astc8x8, false),
            172 => (Format::Astc8x8, true),
            173 => (Format::Astc10x5, false),
            174 => (Format::Astc10x5, true),
            175 => (Format::Astc10x6, false),
            176 => (Format::Astc10x6, true),
            177 => (Format::Astc10x8, false),
            178 => (Format::Astc10x8, true),
            179 => (Format::Astc10x10, false),
            180 => (Format::Astc10x10, true),
            181 => (Format::Astc12x10, false),
            182 => (Format::Astc12x10, true),
            183 => (Format::Astc12x12, false),
            184 => (Format::Astc12x12, true),
            _ => return None,
        })
    }

    /// Per-channel error weights (R, G, B, A) for the channels this format stores.
    ///
    /// BC7 always weights alpha, even for opaque images, so mode 6/7 p-bit choices keep
    /// alpha at exactly 255.
    #[doc(hidden)]
    pub fn error_weights(self) -> [u32; 4] {
        match self {
            Format::Bc1 => [1, 1, 1, 0],
            Format::Bc3 => [1, 1, 1, 1],
            Format::Bc4 => [1, 0, 0, 0],
            Format::Bc5 => [1, 1, 0, 0],
            Format::Bc6h | Format::Bc6hSf16 => [1, 1, 1, 0],
            Format::Bc7 => [1, 1, 1, 1],
            Format::Etc2Rgb => [1, 1, 1, 0],
            Format::Etc2Rgba | Format::Etc2RgbA1 => [1, 1, 1, 1],
            Format::EacR11 | Format::EacR11Snorm => [1, 0, 0, 0],
            Format::EacRg11 | Format::EacRg11Snorm => [1, 1, 0, 0],
            astc!() | Format::Uastc | Format::Etc1s => [1, 1, 1, 1],
        }
    }

    /// Channels to score in metrics.
    #[doc(hidden)]
    pub fn metric_channels(self, has_alpha: bool) -> Vec<usize> {
        match self {
            Format::Bc1 | Format::Bc6h | Format::Bc6hSf16 | Format::Etc2Rgb => vec![0, 1, 2],
            Format::Bc4 | Format::EacR11 | Format::EacR11Snorm => vec![0],
            Format::Bc5 | Format::EacRg11 | Format::EacRg11Snorm => vec![0, 1],
            Format::Bc3 | Format::Bc7 | Format::Etc2Rgba | Format::Etc2RgbA1 if has_alpha => vec![0, 1, 2, 3],
            Format::Bc3 | Format::Bc7 | Format::Etc2Rgba | Format::Etc2RgbA1 => vec![0, 1, 2],
            astc!() | Format::Uastc | Format::Etc1s if has_alpha => vec![0, 1, 2, 3],
            astc!() | Format::Uastc | Format::Etc1s => vec![0, 1, 2],
        }
    }

    /// Encodes one 4x4 block. Only the first [`Format::block_bytes`] bytes are meaningful.
    ///
    /// # Panics
    ///
    /// For ASTC ([`Format::is_astc`]), which is encoded a surface at a time.
    #[doc(hidden)]
    pub fn encode_block(self, px: &Block, w: &[u32; 4], opts: impl Into<BlockOpts>) -> [u8; 16] {
        let opts = opts.into();
        let effort = opts.effort;
        let mut out = [0u8; 16];
        match self {
            Format::Bc1 => out[..8].copy_from_slice(&bc1::encode_fast(px, effort)),
            Format::Bc3 => out = bc3::encode_block(px, effort),
            Format::Bc4 => out[..8].copy_from_slice(&bc4::encode_channel(&bc4::channel(px, 0), effort)),
            Format::Bc5 => {
                out[..8].copy_from_slice(&bc4::encode_channel(&bc4::channel(px, 0), effort));
                out[8..].copy_from_slice(&bc4::encode_channel(&bc4::channel(px, 1), effort));
            }
            Format::Bc6h | Format::Bc6hSf16 => out = bc6h::encode_ldr(px, effort, self.is_signed()),
            Format::Bc7 => out = bc7::encode(px, w, opts.searched()),
            Format::Etc2Rgb => out[..8].copy_from_slice(&etc::encode_block(px, effort)),
            Format::Etc2Rgba => out = etc::encode_block_rgba(px, effort),
            Format::Etc2RgbA1 => out[..8].copy_from_slice(&etc::encode_block_a1(px, effort)),
            Format::EacR11 | Format::EacRg11 | Format::EacR11Snorm | Format::EacRg11Snorm => {
                let kind = if self.is_signed() {
                    eac::Kind::R11Snorm
                } else {
                    eac::Kind::R11
                };
                for c in 0..self.block_bytes() / 8 {
                    out[c * 8..c * 8 + 8].copy_from_slice(&eac::encode_kind(&bc4::channel(px, c), kind, effort));
                }
            }
            Format::Uastc => out = uastc::encode_block(px, effort, opts.luma_alpha),
            Format::Etc1s => out = etc1s::encode::encode_block(px),
            astc!() => panic!("{self}: {NOT_4X4}"),
        }
        out
    }

    /// Decodes one 4x4 block.
    ///
    /// # Panics
    ///
    /// For ASTC ([`Format::is_astc`]), which is decoded a surface at a time.
    #[doc(hidden)]
    pub fn decode_block(self, raw: &[u8], out: &mut Block) {
        match self {
            Format::Bc1 => bc1::decode(raw, out),
            Format::Bc3 => bc3::decode(raw, out),
            Format::Bc4 => bc4::decode_bc4(raw, out),
            Format::Bc5 => bc4::decode_bc5(raw, out),
            Format::Bc6h | Format::Bc6hSf16 => bc6h::decode_ldr(raw, out, self.is_signed()),
            Format::Bc7 => bc7::decode(raw, out),
            Format::Etc2Rgb => etc::decode(raw, out),
            Format::Etc2Rgba => etc::decode_rgba(raw, out),
            Format::Etc2RgbA1 => etc::decode_a1(raw, out),
            Format::EacR11 | Format::EacR11Snorm => eac::decode_r11_block(raw, out, self.is_signed()),
            Format::EacRg11 | Format::EacRg11Snorm => eac::decode_rg11_block(raw, out, self.is_signed()),
            Format::Uastc => uastc::decode(raw, out),
            Format::Etc1s => etc1s::decode(raw, out),
            astc!() => panic!("{self}: {NOT_4X4}"),
        }
    }
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Format {
    type Err = crate::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Format::ALL
            .iter()
            .copied()
            .find(|f| f.name().eq_ignore_ascii_case(s))
            .with_context(|| format!("unknown format '{s}' (expected bc1, bc3, bc4, bc5, bc6h, bc6h-sf16, bc7, etc2-rgb, etc2-rgba, etc2-rgb-a1, eac-r11, eac-rg11, eac-r11-snorm, eac-rg11-snorm, astc-4x4 ... astc-12x12, uastc, etc1s)"))
    }
}
