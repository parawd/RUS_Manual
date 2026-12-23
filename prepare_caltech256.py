"""将 Caltech256 原图转成 RUS 可读取的颜色、HOG 和 LBP 三视图 NPZ。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np


_IMAGE_SIZE = 64
_RGB_BINS = 16
_HOG_CELL_SIZE = 16
_HOG_BINS = 9
_HOG_SIDE = _IMAGE_SIZE // _HOG_CELL_SIZE
_HOG_CELL_IDS = np.repeat(
    np.repeat(np.arange(_HOG_SIDE ** 2).reshape(_HOG_SIDE, _HOG_SIDE), _HOG_CELL_SIZE, axis=0),
    _HOG_CELL_SIZE, axis=1,
)
_VIEW_DIMS = (3 * _RGB_BINS, (_HOG_SIDE - 1) ** 2 * 4 * _HOG_BINS, 256)
_DEFAULT_OUTPUT = Path(__file__).resolve().parent / "datasets" / "Caltech256-images-features.npz"


def _image_entries(source, stack):
    if source.is_dir():
        entries = (
            (f"{folder.name}/{path.name}", path)
            for folder in source.iterdir() if folder.is_dir()
            for path in folder.iterdir() if path.is_file()
        )

        def open_image(path):
            return path.open("rb")
    elif source.suffix.lower() == ".zip":
        archive = stack.enter_context(ZipFile(source))
        entries = ((member.filename, member) for member in archive.infolist() if not member.is_dir())
        open_image = archive.open
    elif source.suffix.lower() == ".tar":
        archive = stack.enter_context(tarfile.open(source, "r:"))
        entries = ((member.name, member) for member in archive if member.isfile())
        open_image = archive.extractfile
    else:
        raise ValueError("Caltech256 原图需要使用类别目录、ZIP 或 TAR。")

    images = {}
    for name, entry in entries:
        path = PurePosixPath(name)
        if path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        category = re.fullmatch(r"(\d{3})\..+", path.parent.name)
        if category is None:
            continue
        label = int(category[1])
        if not 1 <= label <= 257:
            raise ValueError(f"Caltech256 类别编号超出 001–257：{path.parent.name}")
        sample = f"{path.parent.name}/{path.name}"
        if sample in images:
            raise ValueError(f"Caltech256 出现重复图片路径：{sample}")
        images[sample] = (label, entry)

    if not images:
        raise ValueError(f"{source} 中未找到 Caltech256 的编号类别目录及 JPEG 图片。")
    return images, open_image


def _hog(gray):
    dy, dx = np.gradient(gray)
    angles = np.arctan2(dy, dx) % np.pi
    bins = (angles * (_HOG_BINS / np.pi)).astype(np.intp)
    np.minimum(bins, _HOG_BINS - 1, out=bins)
    cells = np.bincount(
        (_HOG_CELL_IDS * _HOG_BINS + bins).ravel(),
        weights=np.hypot(dx, dy).ravel(),
        minlength=_HOG_SIDE ** 2 * _HOG_BINS,
    ).reshape(_HOG_SIDE, _HOG_SIDE, _HOG_BINS)
    blocks = np.concatenate((cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]), axis=2)
    # 对相邻 2×2 个单元的梯度直方图做 L2-Hys 归一化。
    blocks /= np.linalg.norm(blocks, axis=2, keepdims=True).clip(1e-8)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.linalg.norm(blocks, axis=2, keepdims=True).clip(1e-8)
    return blocks.ravel()


def _lbp(gray):
    center = gray[1:-1, 1:-1]
    neighbors = (
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
        gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2],
    )
    codes = np.zeros(center.shape, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        codes |= (neighbor >= center).astype(np.uint8) << bit
    return np.bincount(codes.ravel(), minlength=256) / codes.size


def _descriptors(rgb):
    pixels = np.asarray(rgb)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
    color = np.concatenate([
        np.bincount((channel // (256 // _RGB_BINS)).ravel(), minlength=_RGB_BINS)
        for channel in pixels.transpose(2, 0, 1)
    ]) / gray.size
    return color, _hog(gray), _lbp(gray)


def prepare(source: Path, output: Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("从 Caltech256 原图提取特征需要 Pillow（python -m pip install pillow）。") from exc

    source = Path(source)
    output = Path(output)
    if source.is_dir() and (source / "256_ObjectCategories").is_dir():
        source = source / "256_ObjectCategories"
    if output.suffix.lower() != ".npz":
        raise ValueError("输出路径需要以 .npz 结尾。")
    if output.exists():
        raise FileExistsError(f"输出已存在：{output}")

    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    with ExitStack() as stack:
        images, open_image = _image_entries(source, stack)
        names = sorted(images)
        labels = np.empty(len(names), dtype=np.int64)
        views = [np.empty((len(names), dim), dtype=np.float32) for dim in _VIEW_DIMS]
        for index, name in enumerate(names):
            label, entry = images[name]
            try:
                with open_image(entry) as stream, Image.open(stream) as image:
                    image.draft("RGB", (_IMAGE_SIZE, _IMAGE_SIZE))
                    rgb = image.convert("RGB").resize((_IMAGE_SIZE, _IMAGE_SIZE), bilinear)
                    features = _descriptors(rgb)
            except (OSError, ValueError) as exc:
                raise ValueError(f"无法读取 Caltech256 图片：{name}。") from exc
            for view, row in zip(views, features):
                view[index] = row
            labels[index] = label

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(
            temporary, n_views=len(views), labels=labels, sample_names=np.asarray(names),
            **{f"view_{index}": view for index, view in enumerate(views)},
        )
        if output.exists():
            raise FileExistsError(f"输出已存在：{output}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(labels), len(np.unique(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Caltech256 原图 ZIP、TAR 或目录")
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        samples, classes = prepare(args.source, args.output)
    except (OSError, ValueError, ImportError, BadZipFile, tarfile.TarError) as exc:
        parser.exit(status=1, message=f"{exc}\n")
    print(f"{args.output}  样本 {samples}  类别 {classes}  视图维度 {_VIEW_DIMS}")


if __name__ == "__main__":
    main()
