"""读取预提取特征数据集，供训练脚本和模型使用。

load_dataset() 返回训练、验证、测试集及模型所需的特征维度和类别数。
每个样本为 ((x1, x2, ...), y)，不同视图按同一行号对应同一个样本。
"""

from __future__ import annotations

import argparse
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


_FILENAMES = {
    "caltech101": ("Caltech101.mat", "caltech101.mat"),
    "scene15": ("Scene15.mat", "scene15.mat", "Scene-15.mat", "15Scene.mat", "scene15_mtv.mat"),
    "cub": ("CUB.mat", "cub.mat", "cub_googlenet_doc2vec_c10.mat"),
    "pie": ("PIE.mat", "pie.mat"),
    "mosi": ("aligned_50_pooled.pkl", "mosi_aligned_50.pkl", "aligned_50.pkl", "mosi.pkl"),
}
DATASETS = tuple(_FILENAMES)
_MAT_LABELS = ("gt", "y", "gnd", "labels", "label", "truth", "truelabel")
_MOSI_VIEWS = {
    "text": ("text", "language", "linguistic"),
    "vision": ("vision", "visual", "video"),
    "audio": ("audio", "acoustic", "acoustics"),
}
_SPLITS = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation", "dev"),
    "test": ("test",),
}


@dataclass
class DataSplit:
    """views 中的各矩阵是 float32 [N, D]，labels 是 int64 [N]。"""

    views: tuple[np.ndarray, ...]
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[tuple[np.ndarray, ...], np.int64]:
        return tuple(view[index] for view in self.views), self.labels[index]

    def subset(self, indices: np.ndarray) -> DataSplit:
        return DataSplit(tuple(view[indices] for view in self.views), self.labels[indices])


@dataclass
class DatasetBundle:
    train: DataSplit
    val: DataSplit
    test: DataSplit
    modalities: tuple[str, ...]
    class_values: tuple[int, ...]
    path: Path

    @property
    def input_dims(self) -> tuple[int, ...]:
        return tuple(view.shape[1] for view in self.train.views)

    @property
    def num_classes(self) -> int:
        return len(self.class_values)

    def make_dataloaders(
        self, batch_size: int = 64, *, seed: int = 42, num_workers: int = 0
    ):
        """返回 train/val/test DataLoader。批次格式为 (views, labels)。"""
        import torch
        from torch.utils.data import DataLoader

        loaders = {}
        for name, split in (("train", self.train), ("val", self.val), ("test", self.test)):
            training = name == "train"
            loaders[name] = DataLoader(
                split,
                batch_size=batch_size,
                shuffle=training,
                generator=torch.Generator().manual_seed(seed),
                num_workers=num_workers,
            )
        return loaders


def _resolve_path(name: str, path: str | Path | None, data_root: str | Path) -> Path:
    if path is not None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"数据文件不存在：{path}")
        return path

    root = Path(data_root).expanduser()
    folders = {
        "caltech101": ("caltech101", "Caltech101"),
        "scene15": ("scene15", "Scene15", "Scene-15"),
        "cub": ("cub", "CUB", "Cub"),
        "pie": ("pie", "PIE", "Pie"),
        "mosi": ("mosi", "MOSI", "mosi_aligned_50"),
    }
    for filename in _FILENAMES[name]:
        for folder in (*folders[name], ""):
            candidate = root / folder / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"在 {root} 中找不到 {name}，请用 path 指定数据文件。")


def _field(data: dict, names: Sequence[str], context: str) -> str:
    for name in names:
        if name in data:
            return name
    raise ValueError(f"{context} 需要字段 {tuple(names)}，文件内找到 {tuple(data)}。")


def _numeric_array(value, context: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not array.size:
        raise ValueError(f"{context} 需要非空的实数数组，得到 {array.shape} / {array.dtype}。")
    return array


def _labels(value, context: str) -> np.ndarray:
    labels = np.atleast_1d(_numeric_array(value, context).squeeze())
    if labels.ndim != 1 or not np.isfinite(labels).all():
        raise ValueError(f"{context} 需要每个样本一个有限的数值标签，得到 {np.shape(value)}。")
    return labels


def _select_views(modalities: Sequence[str] | None, available: Sequence[str]) -> tuple[str, ...]:
    chosen = tuple(available) if modalities is None else tuple(name.lower() for name in modalities)
    if len(set(chosen)) != len(chosen) or len(chosen) < 2 or not set(chosen) <= set(available):
        raise ValueError(f"请选择至少两个不同的视图，可用视图为 {tuple(available)}。")
    return chosen


def _stratified_split(
    full: DataSplit, val_ratio: float, test_ratio: float, seed: int
) -> dict[str, DataSplit]:
    """在每个类别内划分，并给所有视图使用同一组样本索引。"""
    rng = np.random.default_rng(seed)
    buckets = {"train": [], "val": [], "test": []}
    for label in np.unique(full.labels):
        idx = rng.permutation(np.flatnonzero(full.labels == label))
        n = len(idx)
        min_test = int(test_ratio > 0)
        if n < 2 + min_test:
            raise ValueError(f"类别 {label} 只有 {n} 个样本，无法分到每个所需的子集。")
        n_test = min(max(1, round(n * test_ratio)), n - 2) if min_test else 0
        n_val = min(max(1, round(n * val_ratio)), n - n_test - 1)
        buckets["test"].extend(idx[:n_test])
        buckets["val"].extend(idx[n_test:n_test + n_val])
        buckets["train"].extend(idx[n_test + n_val:])
    return {name: full.subset(rng.permutation(idx)) for name, idx in buckets.items() if idx}


def _read_mat(path: Path) -> dict:
    from scipy.io import loadmat

    try:
        return {key.lower(): value for key, value in loadmat(path).items()
                if not key.startswith("__")}
    except NotImplementedError:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("读取 MATLAB v7.3 文件需要安装 h5py。") from exc

    # MATLAB v7.3 在 HDF5 中颠倒了维度顺序，cell 元素保存为引用。
    with h5py.File(path, "r") as file:
        def read_array(node):
            array = node[()].T
            if h5py.check_dtype(ref=node.dtype) is not None:
                cells = np.empty(array.shape, dtype=object)
                for index in np.ndindex(array.shape):
                    ref = array[index]
                    cells[index] = read_array(file[ref]) if ref else None
                return cells
            return array

        return {key.lower(): read_array(node) for key, node in file.items()
                if not key.startswith("#") and isinstance(node, h5py.Dataset)}


def _mat_partition(
    data: dict, label_keys: Sequence[str], mat_sample_axis: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from scipy.sparse import issparse

    label_key = _field(data, label_keys, "MAT 标签")
    labels = _labels(data[label_key], label_key)
    if np.any(labels != np.floor(labels)):
        raise ValueError(f"{label_key} 必须包含整数类别标签。")
    numbered = sorted(
        (key for key in data if re.fullmatch(r"(x|view|fea|feature)_?\d+", key)),
        key=lambda key: int(re.search(r"\d+$", key)[0]),
    )
    if len(numbered) >= 2:
        sources = [data[key] for key in numbered]
    else:
        key = _field(data, ("x", "fea", "views", "features", "data", "xcell"), "MAT 特征")
        cells = np.asarray(data[key])
        if cells.dtype != object:
            raise ValueError(f"MAT {key} 需要包含多个视图的 cell 数组。")
        sources = cells.ravel(order="F")

    views = {}
    for i, source in enumerate(sources, start=1):
        name = f"view{i}"
        matrix = _numeric_array(source.toarray() if issparse(source) else source, name)
        if matrix.ndim != 2:
            raise ValueError(f"{name} 需要二维矩阵，得到 {matrix.shape}。")
        if mat_sample_axis == "auto" and matrix.shape == (len(labels), len(labels)):
            raise ValueError(f"{name} 的样本轴不明确，请指定 mat_sample_axis='rows' 或 'cols'。")
        if mat_sample_axis == "cols" or (mat_sample_axis == "auto" and matrix.shape[0] != len(labels)):
            matrix = matrix.T
        if matrix.shape[0] != len(labels):
            raise ValueError(f"{name} 有 {matrix.shape[0]} 行，标签有 {len(labels)} 项。")
        views[name] = np.asarray(matrix, dtype=np.float32)
    return labels, views


def _load_mat(path, modalities, label_key, mat_sample_axis, val_ratio, test_ratio, seed):
    data = _read_mat(path)
    label_keys = (label_key.lower(),) if label_key else _MAT_LABELS
    groups = {}
    for split, aliases in _SPLITS.items():
        for alias in aliases:
            suffix = "_" + alias
            group = {key[:-len(suffix)]: value for key, value in data.items()
                     if key.endswith(suffix)}
            if any(key in group for key in label_keys):
                if split in groups:
                    raise ValueError(f"MAT 文件包含多套 {split} 字段。")
                groups[split] = group

    if groups and not {"train", "test"} <= groups.keys():
        raise ValueError("MAT 文件有预设划分时，需要同时提供训练集和测试集。")
    training = groups.pop("train") if groups else data
    labels, views = _mat_partition(training, label_keys, mat_sample_axis)
    names = _select_views(modalities, tuple(views))
    train = DataSplit(tuple(views[name] for name in names), labels)

    if not groups:
        return _stratified_split(train, val_ratio, test_ratio, seed), names

    splits = {"train": train}
    for split, group in groups.items():
        labels, partition = _mat_partition(group, label_keys, mat_sample_axis)
        if tuple(partition) != tuple(views):
            raise ValueError(f"MAT {split} 的视图与训练集不同。")
        splits[split] = DataSplit(tuple(partition[name] for name in names), labels)
    if "val" not in splits:
        splits.update(_stratified_split(train, val_ratio, 0.0, seed))
    return splits, names


def _pool_mosi(group: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """利用时间步掩码、序列长度或非零帧将 [N,T,D] 汇总为 [N,D]。"""
    values = _numeric_array(group[key], f"MOSI {key}").astype(np.float32, copy=True)
    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if values.ndim == 2:
        return values, np.ones(len(values), dtype=bool)
    if values.ndim != 3:
        raise ValueError(f"MOSI {key} 需要 [N,D] 或 [N,T,D] 特征，得到 {values.shape}。")

    n_samples, n_steps, _ = values.shape
    if key + "_mask" in group:
        mask = np.asarray(group[key + "_mask"])
        if mask.shape != values.shape[:2] or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"MOSI {key}_mask 应为 [N,T] 的二值掩码。")
        mask = mask.astype(bool)
    elif key + "_lengths" in group:
        lengths = _labels(group[key + "_lengths"], key + "_lengths")
        if (len(lengths) != n_samples or np.any((lengths < 0) | (lengths > n_steps))
                or np.any(lengths != np.floor(lengths))):
            raise ValueError(f"MOSI {key}_lengths 的样本数或长度值有误。")
        mask = np.arange(n_steps) < lengths[:, None]
    else:
        mask = np.any(values != 0, axis=2)

    frame_counts = mask.sum(axis=1)
    values[~mask] = 0.0
    pooled = values.sum(axis=1, dtype=np.float64) / np.maximum(frame_counts[:, None], 1)
    return pooled.astype(np.float32), frame_counts > 0


def _load_mosi(path, modalities, task, zero_policy, label_key, sentiment_offset, trust_pickle):
    if not trust_pickle:
        raise ValueError("请确认 MOSI 的 pickle 文件来源可信，再设置 trust_pickle=True。")
    with path.open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")
    if not isinstance(data, dict):
        raise ValueError("MOSI pickle 需要保存 train、valid/val、test 字典。")
    data = {key.lower(): value for key, value in data.items()}
    aliases = {alias: name for name, keys in _MOSI_VIEWS.items() for alias in keys}
    requested = ("text", "vision") if modalities is None else tuple(
        aliases.get(name.lower(), name.lower()) for name in modalities
    )
    names = _select_views(requested, tuple(_MOSI_VIEWS))
    label_keys = ((label_key.lower(),) if label_key else
                  ("regression_labels", "labels", "y", "label", "sentiment"))
    splits = {}
    for split, options in _SPLITS.items():
        group = data[_field(data, options, f"MOSI {split} 划分")]
        if not isinstance(group, dict):
            raise ValueError(f"MOSI {split} 需要用字典保存特征和标签。")
        group = {key.lower(): value for key, value in group.items()}
        label_field = _field(group, label_keys, f"MOSI {split} 标签")
        scores = _labels(group[label_field], label_field).astype(np.float64) - sentiment_offset
        if not np.isfinite(scores).all() or np.any(np.abs(scores) > 3.00001):
            raise ValueError("MOSI 情感分数应在 [-3, 3]，请检查 label_key 和 sentiment_offset。")

        if task == 2:
            labels = (scores >= 0).astype(np.int64)
            keep = (scores != 0) if zero_policy == "drop" else np.ones(len(scores), dtype=bool)
        else:
            labels = (np.sign(scores) * np.floor(np.abs(scores) + 0.5) + 3).astype(np.int64)
            keep = np.ones(len(scores), dtype=bool)

        views = []
        for name in names:
            key = _field(group, _MOSI_VIEWS[name], f"MOSI {split} {name}")
            view, valid = _pool_mosi(group, key)
            if len(view) != len(labels):
                raise ValueError(f"MOSI {split} 的 {key} 特征数量与标签数量不同。")
            keep &= valid
            views.append(view)
        splits[split] = DataSplit(tuple(view[keep] for view in views), labels[keep])
    return splits, names


def _prepare(splits, class_values, standardize):
    train = splits["train"]
    train_classes = np.unique(train.labels)
    if len(train_classes) < 2:
        raise ValueError("训练集预处理后需要至少两个类别。")
    classes = train_classes if class_values is None else class_values
    dims = tuple(view.shape[1] for view in train.views)
    for name, split in splits.items():
        if not len(split):
            raise ValueError(f"{name} 集在预处理后为空。")
        if tuple(view.shape for view in split.views) != tuple((len(split), d) for d in dims):
            raise ValueError(f"{name} 集的特征维度或样本数量与标签及训练集不一致。")
        if not np.isin(split.labels, classes).all():
            raise ValueError(f"{name} 集含有标签映射之外的类别。")
        if not all(np.isfinite(view).all() for view in split.views):
            raise ValueError(f"{name} 集包含非有限特征。")
        split.labels = np.searchsorted(classes, split.labels).astype(np.int64)

    if standardize:
        # 按视图拟合训练集统计量，再应用到验证集和测试集。
        for i, view in enumerate(train.views):
            mean = view.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = view.std(axis=0, dtype=np.float64).astype(np.float32)
            std[std < 1e-6] = 1.0
            for split in splits.values():
                split.views[i][:] -= mean
                split.views[i][:] /= std
                if not np.isfinite(split.views[i]).all():
                    raise ValueError("标准化后的特征超出了 float32 数值范围。")
    return tuple(int(label) for label in classes)


def load_dataset(
    name: str,
    path: str | Path | None = None,
    *,
    data_root: str | Path = Path(__file__).resolve().parent / "datasets",
    modalities: Sequence[str] | None = None,
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    standardize: bool = True,
    label_key: str | None = None,
    mat_sample_axis: str = "auto",
    task: int = 2,
    zero_policy: str = "drop",
    sentiment_offset: float = 0.0,
    trust_pickle: bool = False,
) -> DatasetBundle:
    """加载一个支持的数据集。

    MAT 默认读取全部视图，可通过 modalities=("view1", "view2") 指定。
    无预设划分时按类别划分，比例按总样本数计算。MAT 已有独立测试集时，
    缺少的验证集从原训练集划分。MOSI 使用文件已有划分，默认取 text、vision，
    二分类按分数正负区分并过滤零分样本，可设 zero_policy="nonnegative" 保留。
    """
    name = name.casefold().removesuffix(".mat")
    if name not in DATASETS:
        raise ValueError(f"未知数据集 {name}，可用数据集为 {DATASETS}。")
    source = _resolve_path(name, path, data_root)
    if name == "mosi":
        if task not in (2, 7) or zero_policy not in ("drop", "nonnegative"):
            raise ValueError("MOSI 的 task 应为 2 或 7，zero_policy 应为 drop 或 nonnegative。")
        splits, names = _load_mosi(
            source, modalities, task, zero_policy, label_key, sentiment_offset, trust_pickle,
        )
        class_values = np.arange(task)
    else:
        if not (0 < val_ratio and 0 < test_ratio and val_ratio + test_ratio < 1):
            raise ValueError("val_ratio 和 test_ratio 均应大于零，且两者之和小于 1。")
        if mat_sample_axis not in ("auto", "rows", "cols"):
            raise ValueError("mat_sample_axis 应为 auto、rows 或 cols。")
        splits, names = _load_mat(
            source, modalities, label_key, mat_sample_axis, val_ratio, test_ratio, seed,
        )
        class_values = None
    classes = _prepare(splits, class_values, standardize)
    return DatasetBundle(splits["train"], splits["val"], splits["test"], names, classes, source)


def add_dataset_arguments(parser) -> None:
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", dest="path", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "datasets")
    parser.add_argument("--modalities", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--label-key")
    parser.add_argument("--mat-sample-axis", choices=("auto", "rows", "cols"), default="auto")
    parser.add_argument("--no-standardize", dest="standardize", action="store_false")
    parser.add_argument("--task", type=int, choices=(2, 7), default=2)
    parser.add_argument("--zero-policy", choices=("drop", "nonnegative"), default="drop")
    parser.add_argument("--sentiment-offset", type=float, default=0.0)
    parser.add_argument("--trust-pickle", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description="检查数据读取、划分和特征维度。")
    add_dataset_arguments(parser)
    options = vars(parser.parse_args())
    dataset = load_dataset(options.pop("dataset"), **options)

    print(f"文件 {dataset.path}")
    print(f"视图 {dict(zip(dataset.modalities, dataset.input_dims))}，类别数 {dataset.num_classes}")
    for name, split in (("train", dataset.train), ("val", dataset.val), ("test", dataset.test)):
        print(f"{name:>5}  {len(split):>5} 个样本")


if __name__ == "__main__":
    main()
