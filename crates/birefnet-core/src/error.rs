//! Canonical error type for `birefnet-core`.

use std::fmt;

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ErrorKind {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid bundle metadata: {0}")]
    Metadata(String),

    #[error("invalid tensor shape or byte length: {0}")]
    Shape(String),

    #[error("image decoding/encoding error: {0}")]
    Image(#[from] image::ImageError),
}

/// Error returned by `birefnet-core` operations.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
}

impl Error {
    pub(crate) fn metadata(msg: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Metadata(msg.into()),
        }
    }

    pub(crate) fn shape(msg: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Shape(msg.into()),
        }
    }

    /// Returns `true` if this error originated from filesystem or stream I/O.
    #[must_use]
    pub const fn is_io(&self) -> bool {
        matches!(self.kind, ErrorKind::Io(_))
    }

    /// Returns `true` if this error originated from invalid or missing bundle metadata.
    #[must_use]
    pub const fn is_metadata(&self) -> bool {
        matches!(self.kind, ErrorKind::Metadata(_))
    }

    /// Returns `true` if this error originated from a tensor shape or buffer size mismatch.
    #[must_use]
    pub const fn is_shape(&self) -> bool {
        matches!(self.kind, ErrorKind::Shape(_))
    }

    /// Returns `true` if this error originated from image decoding or encoding.
    #[must_use]
    pub const fn is_image(&self) -> bool {
        matches!(self.kind, ErrorKind::Image(_))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.kind.source()
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self {
            kind: ErrorKind::Io(err),
        }
    }
}

impl From<image::ImageError> for Error {
    fn from(err: image::ImageError) -> Self {
        Self {
            kind: ErrorKind::Image(err),
        }
    }
}
