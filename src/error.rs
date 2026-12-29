//! What a failed call returns.

use std::borrow::Cow;
use std::error::Error as StdError;
use std::fmt;

/// Why reading or writing a file failed. Its text says what is wrong, [`Error::kind`] what a caller can do about it,
/// and [`source`](StdError::source) what caused it, where something else did.
pub struct Error {
    kind: ErrorKind,
    message: Cow<'static, str>,
    source: Option<Box<dyn StdError + Send + Sync>>,
}

/// The kind of an [`Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// A file could not be read or written.
    Io,
    /// The data is damaged, cut short, or not the kind of file it was read as.
    Invalid,
    /// There is nothing wrong with the data, but mipple does not read it, or the file format cannot hold it.
    Unsupported,
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            kind,
            message: message.into(),
            source: None,
        }
    }

    /// `e` as it is, without a message about what was being done.
    pub(crate) fn from_other(e: impl Kind) -> Self {
        Self::new(e.error_kind(), e.to_string())
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)?;
        match &self.source {
            Some(s) => write!(f, ": {s}"),
            None => Ok(()),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_ref().map(|s| &**s as _)
    }
}

/// The kind of [`Error`] another error becomes.
pub(crate) trait Kind: StdError + Send + Sync + 'static {
    fn error_kind(&self) -> ErrorKind;
}

impl Kind for Error {
    fn error_kind(&self) -> ErrorKind {
        self.kind
    }
}

impl Kind for std::io::Error {
    fn error_kind(&self) -> ErrorKind {
        ErrorKind::Io
    }
}

impl Kind for pixelsmelt::Error {
    fn error_kind(&self) -> ErrorKind {
        use pixelsmelt::ErrorKind as K;
        match self.kind() {
            K::Io => ErrorKind::Io,
            K::UnknownFormat | K::FeatureDisabled | K::Unsupported | K::LimitExceeded => ErrorKind::Unsupported,
            _ => ErrorKind::Invalid,
        }
    }
}

impl Kind for image::ImageError {
    fn error_kind(&self) -> ErrorKind {
        match self {
            Self::IoError(_) => ErrorKind::Io,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            _ => ErrorKind::Invalid,
        }
    }
}

/// Says what was being done when something failed.
pub(crate) trait Context<T>: Sized {
    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T>;

    fn context(self, message: &'static str) -> Result<T> {
        self.with_context(|| message)
    }
}

/// Something missing: the data is [`ErrorKind::Invalid`].
impl<T> Context<T> for Option<T> {
    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T> {
        self.ok_or_else(|| Error::new(ErrorKind::Invalid, message()))
    }
}

impl<T, E: Kind> Context<T> for std::result::Result<T, E> {
    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T> {
        self.map_err(|e| Error {
            kind: e.error_kind(),
            message: message().into(),
            source: Some(Box::new(e)),
        })
    }
}

/// Returns an [`Error`] of the [`ErrorKind`] named first, with a formatted message.
macro_rules! bail {
    ($kind:ident, $($message:tt)+) => {
        return Err($crate::error::Error::new($crate::error::ErrorKind::$kind, format!($($message)+)))
    };
}

/// [`bail!`] unless the condition holds.
macro_rules! ensure {
    ($cond:expr, $kind:ident, $($message:tt)+) => {
        if !$cond {
            $crate::error::bail!($kind, $($message)+);
        }
    };
}

pub(crate) use {bail, ensure};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_kind_of_failure_it_was() {
        let missing = crate::Surface::load(std::path::Path::new("no such file.png")).unwrap_err();
        assert_eq!(missing.kind(), ErrorKind::Io);
        assert!(missing.source().is_some(), "{missing:?}");
        assert_eq!(crate::ktx2::read(b"text").unwrap_err().kind(), ErrorKind::Invalid);
        let tex = crate::EncodedTexture {
            format: crate::Format::Etc2Rgb,
            srgb: true,
            width: 4,
            height: 4,
            levels: vec![crate::Level {
                width: 4,
                height: 4,
                data: vec![0; 8],
            }],
            normal_layout: None,
        };
        assert_eq!(crate::dds::write(&tex).unwrap_err().kind(), ErrorKind::Unsupported);
    }
}
