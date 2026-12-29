//! mipple — rate-distortion optimized GPU texture encoding.
//!
//! Pipeline (see `docs/ARCHITECTURE.md`):
//!
//! ```text
//! source image -> mip chain -> base block encode (BCn, ETC2, ASTC) -> RDO pass (LZ-aware) -> KTX2 (+Zstd)
//!                                                                                       \-> benchmark harness
//! ```
//!
//! Covers BC1, BC3, BC4, BC5, BC6H and BC7 (every mode encoded and decoded), ETC2 RGB/RGBA8,
//! EAC R11/RG11 and ASTC LDR at all 14 2D footprints for mobile, UASTC and ETC1S (Basis Universal) for every GPU,
//! a byte-level LZ rate model shared by every format, and a KTX2 writer/reader.
//!
//! ```no_run
//! use mipple::{EncodeOptions, Format, Role, Surface, encode, ktx2};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let image = Surface::load("rock_normal.png".as_ref())?;
//! let mut opts = EncodeOptions::new(Format::Bc5).with_role(Role::Normal);
//! opts.rdo.lambda = 1.0;
//! let (texture, _) = encode(&image, &opts);
//! std::fs::write("rock_normal.ktx2", ktx2::write(&texture, &ktx2::WriteOptions::default())?)?;
//! # Ok(())
//! # }
//! ```
//!
//! What these pages show is stable: it changes only with the major version, except for the `clap` traits that the
//! `cli` feature adds. The block encoders and the benchmark code
//! are public too, since the command line and the tests use them, but hidden here and free to change at any time. So
//! are the encoded bytes: a later version may make different ones of the same picture.

/// The `.astc` container: one level of ASTC blocks.
pub mod astc_file {
    pub use crate::astc::file::{AstcFile, read, write};
}
pub mod dds;
pub mod format;
pub mod gpu;
pub mod hdr;
pub mod ktx2;
pub mod metrics;
pub mod pipeline;
pub mod surface;

#[doc(hidden)]
pub mod alpha;
#[doc(hidden)]
pub mod astc;
#[doc(hidden)]
pub mod bc1;
#[doc(hidden)]
pub mod bc3;
#[doc(hidden)]
pub mod bc4;
#[doc(hidden)]
pub mod bc6h;
#[doc(hidden)]
pub mod bc7;
#[doc(hidden)]
pub mod bench;
#[doc(hidden)]
pub mod check;
#[doc(hidden)]
pub mod color;
#[doc(hidden)]
pub mod eac;
mod error;
#[doc(hidden)]
pub mod etc;
#[doc(hidden)]
pub mod etc1s;
mod exact;
#[doc(hidden)]
pub mod fit;
#[doc(hidden)]
pub mod mips;
#[doc(hidden)]
pub mod prep;
#[doc(hidden)]
pub mod ranker;
#[doc(hidden)]
pub mod rdo;
mod sched;
#[doc(hidden)]
pub mod simd;
mod source;
#[doc(hidden)]
pub mod synth;
#[doc(hidden)]
pub mod uastc;

pub use alpha::AlphaMode;
pub use error::{Error, ErrorKind};
#[doc(hidden)]
pub use format::BlockOpts;
pub use format::{EntropyMode, Format};
pub use pipeline::{
    EncodeOptions, EncodeReport, EncodedTexture, GpuMode, Level, NormalLayout, Role, decode_level, encode, encode_batch,
};
pub use rdo::{RdoParams, RdoStats};
#[doc(hidden)]
pub use surface::Block;
pub use surface::{Rgba, Surface};
