"""Deterministic directory-backed Grain RandomAccessDataSource for segmentation pairs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import grain
import numpy as np
from etils import epath
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)


def _normalize_path(raw: epath.PathLike) -> epath.Path:
    """Convert ``raw`` to an ``etils.epath.Path``, resolving local filesystem paths only."""
    path = epath.Path(raw)
    if "://" in str(path):
        return path
    return path.resolve()


def _index_directory_by_stem(
    directory: epath.Path,
    allowed_exts: frozenset[str],
    label: str,
) -> dict[str, epath.Path]:
    """Scan ``directory`` for files matching ``allowed_exts`` keyed by filename stem."""
    if not directory.exists():
        msg = f"{label} directory does not exist: {directory}"
        raise FileNotFoundError(msg)
    if not directory.is_dir():
        msg = f"{label} path is not a directory: {directory}"
        raise NotADirectoryError(msg)

    stem_to_path: dict[str, epath.Path] = {}
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in allowed_exts:
            continue
        stem = entry.stem
        if stem in stem_to_path:
            msg = (
                f"Duplicate stem {stem!r} in {label} directory {directory}: "
                f"{stem_to_path[stem].name} and {entry.name}."
            )
            raise ValueError(msg)
        stem_to_path[stem] = entry
    return stem_to_path


def _pair_directory(
    image_dir: epath.Path,
    mask_dir: epath.Path,
    allowed_exts: frozenset[str],
    *,
    strict: bool,
) -> list[tuple[str, epath.Path, epath.Path]]:
    images = _index_directory_by_stem(image_dir, allowed_exts, "Image")
    masks = _index_directory_by_stem(mask_dir, allowed_exts, "Mask")

    image_stems = set(images)
    mask_stems = set(masks)
    if strict and image_stems != mask_stems:
        missing_masks = sorted(image_stems - mask_stems)
        missing_images = sorted(mask_stems - image_stems)
        msg = (
            f"Image/mask stem mismatch between {image_dir} and {mask_dir}: "
            f"{len(missing_masks)} images without masks (e.g. {missing_masks[:5]}), "
            f"{len(missing_images)} masks without images (e.g. {missing_images[:5]})."
        )
        raise ValueError(msg)

    common_stems = sorted(image_stems & mask_stems)
    return [(stem, images[stem], masks[stem]) for stem in common_stems]


class SegmentationDirectorySource(grain.sources.RandomAccessDataSource[dict[str, np.ndarray]]):
    """Random-access Grain data source pairing image and mask files by filename stem.

    Uses ``etils.epath.Path`` so both local filesystems and cloud object stores
    (e.g., ``gs://bucket/...``) work seamlessly.

    Files are paired deterministically in lexicographical order of filename stem across
    ``image_dir`` and ``mask_dir``. Each record is loaded on demand as:

    - ``"image"``: ``uint8`` RGB array of shape ``(H, W, 3)``
    - ``"mask"``: ``uint8`` grayscale array of shape ``(H, W)``

    Thread-safe, picklable, and compatible with Grain multiprocessing and checkpointing.
    """

    def __init__(
        self,
        image_dir: epath.PathLike,
        mask_dir: epath.PathLike,
        *,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
        strict: bool = True,
    ) -> None:
        self._directories: tuple[tuple[epath.Path, epath.Path], ...] = (
            (_normalize_path(image_dir), _normalize_path(mask_dir)),
        )
        allowed_exts = frozenset(ext.lower() for ext in extensions)
        records = _pair_directory(
            self._directories[0][0],
            self._directories[0][1],
            allowed_exts,
            strict=strict,
        )
        if not records:
            msg = f"No paired image/mask files found in {image_dir} and {mask_dir}."
            raise ValueError(msg)
        self._records: tuple[tuple[str, epath.Path, epath.Path], ...] = tuple(records)

    @classmethod
    def from_directories(
        cls,
        directory_pairs: Sequence[tuple[epath.PathLike, epath.PathLike]],
        *,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
        strict: bool = True,
    ) -> SegmentationDirectorySource:
        """Construct a combined source from multiple ``(image_dir, mask_dir)`` directory pairs."""
        if not directory_pairs:
            msg = "directory_pairs must contain at least one (image_dir, mask_dir) pair."
            raise ValueError(msg)
        allowed_exts = frozenset(ext.lower() for ext in extensions)
        resolved_dirs: list[tuple[epath.Path, epath.Path]] = []
        all_records: list[tuple[str, epath.Path, epath.Path]] = []
        for img_dir, msk_dir in directory_pairs:
            img_path = _normalize_path(img_dir)
            msk_path = _normalize_path(msk_dir)
            resolved_dirs.append((img_path, msk_path))
            all_records.extend(_pair_directory(img_path, msk_path, allowed_exts, strict=strict))
        if not all_records:
            msg = "No paired image/mask files found across the provided directories."
            raise ValueError(msg)

        instance = cls.__new__(cls)
        instance._directories = tuple(resolved_dirs)
        instance._records = tuple(all_records)
        return instance

    @property
    def stems(self) -> tuple[str, ...]:
        """Deterministically ordered filename stems for all paired samples."""
        return tuple(stem for stem, _, _ in self._records)

    @property
    def pairs(self) -> tuple[tuple[epath.Path, epath.Path], ...]:
        """Deterministically ordered ``(image_path, mask_path)`` pairs."""
        return tuple((img_path, msk_path) for _, img_path, msk_path in self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if index < 0 or index >= len(self._records):
            msg = f"Index {index} out of bounds for dataset of size {len(self._records)}."
            raise IndexError(msg)
        _, image_path, mask_path = self._records[index]
        with image_path.open("rb") as img_handle, Image.open(img_handle) as img_file:
            image = np.asarray(img_file.convert("RGB"), dtype=np.uint8)
        with mask_path.open("rb") as msk_handle, Image.open(msk_handle) as msk_file:
            mask = np.asarray(msk_file.convert("L"), dtype=np.uint8)
        return {"image": image, "mask": mask}

    def __repr__(self) -> str:
        dirs_repr = ", ".join(f"({im!s}, {gt!s})" for im, gt in self._directories)
        return f"SegmentationDirectorySource(dirs=[{dirs_repr}], size={len(self._records)})"
