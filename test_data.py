import io
import pickle
import tarfile
import tempfile
import unittest
from zipfile import ZipFile
from pathlib import Path

import numpy as np
from scipy.io import savemat

from data import _pool_sentiment, load_dataset
from prepare_caltech256 import prepare


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_har_keeps_official_test_and_splits_by_subject(self):
        root = self.root / "HAR"
        root.mkdir()
        (root / "features.txt").write_text(
            "1 tBodyAcc-mean()-X\n2 tBodyGyro-mean()-X\n3 angle(X,gravityMean)\n",
            encoding="utf-8",
        )
        for split, users in (("train", (1, 2, 3, 4)), ("test", (9, 10))):
            folder = root / split
            folder.mkdir()
            subjects = np.repeat(users, 2)
            labels = np.tile((1, 2), len(users))
            features = np.column_stack((subjects, labels, subjects + 1))
            np.savetxt(folder / f"X_{split}.txt", features)
            np.savetxt(folder / f"y_{split}.txt", labels, fmt="%d")
            np.savetxt(folder / f"subject_{split}.txt", subjects, fmt="%d")

        bundle = load_dataset("har", data_root=self.root, standardize=False)
        self.assertEqual(bundle.modalities, ("accelerometer", "gyroscope"))
        self.assertEqual(bundle.input_dims, (2, 1))
        participants = [set(split.views[0][:, 0]) for split in (bundle.train, bundle.val, bundle.test)]
        self.assertFalse(participants[0] & participants[1])
        self.assertEqual(participants[0] | participants[1], {1, 2, 3, 4})
        self.assertEqual(participants[2], {9, 10})
        for split in (bundle.train, bundle.val, bundle.test):
            np.testing.assert_array_equal(split.views[1][:, 0] - 1, split.labels)

        standardized = load_dataset("har", data_root=self.root)
        for matrix in standardized.train.views:
            np.testing.assert_allclose(matrix.mean(axis=0), 0, atol=1e-6)
        self.assertGreater(standardized.test.views[0].mean(), 1)

        # 预处理版本缺少 subject 文件时仍可划分训练数据，并保留测试集。
        (root / "train" / "subject_train.txt").unlink()
        fallback = load_dataset("har", root, standardize=False)
        np.testing.assert_array_equal(fallback.test.views[0], bundle.test.views[0])
        self.assertEqual(set(fallback.val.labels), {0, 1})

    def test_mfeat_directory_and_archive_keep_order_and_labels(self):
        root = self.root / "mfeat"
        root.mkdir()
        archive_path = root / "mfeat.tar"
        with tarfile.open(archive_path, "w") as archive:
            for name, width, offset in (("fac", 216, 0), ("mor", 6, 3)):
                payload = "".join(
                    f"{i + offset}" + " 0" * (width - 1) + "\n" for i in range(2000)
                ).encode()
                filename = f"mfeat-{name}"
                (root / filename).write_bytes(payload)
                entry = tarfile.TarInfo(f"features/{filename}")
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))

        options = dict(modalities=("mfeat-mor", "fac"), standardize=False)
        extracted = load_dataset("mfeat", data_root=self.root, **options)
        bundled = load_dataset("mfeat", archive_path, **options)
        self.assertEqual(bundled.input_dims, (6, 216))
        self.assertEqual(bundled.modalities, ("mor", "fac"))
        self.assertEqual(bundled.class_values, tuple(range(10)))
        for split, n in (("train", 1400), ("val", 200), ("test", 400)):
            data = getattr(bundled, split)
            self.assertEqual(len(data), n)
            np.testing.assert_array_equal(data.labels, data.views[1][:, 0] // 200)
            np.testing.assert_array_equal(data.views[0][:, 0], data.views[1][:, 0] + 3)
            np.testing.assert_array_equal(data.views[0], getattr(extracted, split).views[0])

    def test_mat_animal_and_explicit_cub_backup(self):
        y = np.repeat((1, 2), 5)
        views = np.empty((1, 2), dtype=object)
        views[0, 0] = np.arange(30, dtype=np.float32).reshape(10, 3).T
        views[0, 1] = np.arange(20, dtype=np.float32).reshape(10, 2)
        for name, filename in (("animal", "Animal.mat"), ("cub", "CUB-bak.mat")):
            mat = self.root / filename
            savemat(mat, {"X": views, "Y": y})
            options = {} if name == "animal" else {"path": mat}
            bundle = load_dataset(name, data_root=self.root, **options)
            self.assertEqual(bundle.class_values, (1, 2))
            self.assertEqual(bundle.input_dims, (3, 2))
            self.assertEqual(bundle.path, mat)

    def test_sentiment_splits_pooling_and_tasks(self):
        scores = np.array([-3, -0.5, 0, 0.5, 3], dtype=np.float32)
        text = np.repeat(np.arange(1, 6, dtype=np.float32)[:, None], 2, axis=1)
        visual = np.broadcast_to(np.arange(1, 4, dtype=np.float32)[None, :, None], (5, 3, 2))
        audio = visual + 1
        group = {
            "text": text, "visual": visual, "audio": audio,
            "vision_mask": np.tile([1, 0, 1], (5, 1)), "audio_lengths": [1, 2, 2, 1, 0],
            "regression_labels": scores.reshape(5, 1, 1),
        }
        for name, filename in (("mosei", "mosei.pkl"), ("mosi", "aligned_50_pooled.pkl")):
            folder = self.root / name
            folder.mkdir()
            with (folder / filename).open("wb") as stream:
                pickle.dump({key: group for key in ("train", "valid", "test")}, stream)
        options = {"data_root": self.root, "standardize": False}
        with self.assertRaisesRegex(ValueError, "trust_pickle"):
            load_dataset("mosei", **options)
        options["trust_pickle"] = True
        mosi = load_dataset("mosi", **options)
        self.assertEqual(mosi.modalities, ("text", "vision"))
        np.testing.assert_array_equal(mosi.test.labels, [0, 0, 1, 1])

        mosei = load_dataset("mosei", **options)
        self.assertEqual(mosei.modalities, ("text", "vision", "audio"))
        for split in (mosei.train, mosei.val, mosei.test):
            np.testing.assert_array_equal(split.labels, [0, 0, 1])
            np.testing.assert_array_equal(split.views[0][:, 0], [1, 2, 4])
            np.testing.assert_allclose(split.views[1], 2)
            np.testing.assert_allclose(split.views[2][:, 0], [2, 2.5, 2])
        seven = load_dataset("mosei", task=7, modalities=("text", "visual"), **options)
        np.testing.assert_array_equal(seven.val.labels, [0, 2, 3, 4, 6])

    def test_pool_sentiment_keeps_padding_out_across_chunks(self):
        frames = np.zeros((5, 700, 400), dtype=np.float64)
        frames[:, 0] = np.arange(1, 6)[:, None]
        frames[:, 2] = np.arange(2, 7)[:, None]
        frames[:, 1] = np.nan
        pooled, valid = _pool_sentiment({"text": frames}, "text", ("text",), "MOSEI text")
        self.assertEqual(pooled.dtype, np.float32)
        np.testing.assert_allclose(pooled[:, 0], [1.5, 2.5, 3.5, 4.5, 5.5])
        self.assertTrue(valid.all())
        self.assertTrue(np.isnan(frames[:, 1]).all())

    def test_coil20_flattens_image_views_without_mixing_samples(self):
        rows = np.arange(12 * 2 * 3).reshape(12, 2, 3)
        labels = np.repeat((1, 2), 6)
        savemat(self.root / "COIL20.mat", {
            "X1": rows, "X2": np.moveaxis(rows + 17, 0, -1), "Y": labels,
        })
        bundle = load_dataset("coil20", data_root=self.root, standardize=False)
        self.assertEqual(bundle.input_dims, (6, 6))
        self.assertFalse(bundle.multilabel)
        for split in (bundle.train, bundle.val, bundle.test):
            np.testing.assert_array_equal(split.views[1], split.views[0] + 17)
            np.testing.assert_array_equal(split.labels, split.views[0][:, 0] // 36)

    def test_mirflickr_preserves_every_label_and_aligned_view(self):
        ids = np.arange(20)
        labels = np.column_stack((ids % 2, ids % 3 == 0, ids % 5 == 0))
        views = np.empty((1, 2), dtype=object)
        views[0, 0] = ids[:, None]
        views[0, 1] = (ids + 5)[:, None]
        savemat(self.root / "MIRFlickr.mat", {"view": views, "label": labels})
        bundle = load_dataset("mirflickr", data_root=self.root, standardize=False)
        self.assertTrue(bundle.multilabel)
        self.assertEqual(bundle.num_classes, 3)
        all_ids = []
        for split in (bundle.train, bundle.val, bundle.test):
            idx = split.views[0][:, 0].astype(int)
            all_ids.extend(idx)
            self.assertEqual(split.labels.dtype, np.float32)
            np.testing.assert_array_equal(split.labels, labels[idx])
            np.testing.assert_array_equal(split.views[1][:, 0], idx + 5)
        self.assertEqual(sorted(all_ids), list(ids))

        labels[0, 0] = 2
        savemat(self.root / "MIRFlickr.mat", {"view": views, "label": labels})
        with self.assertRaisesRegex(ValueError, "二值矩阵"):
            load_dataset("mirflickr", data_root=self.root)

    def test_npz_accepts_numbered_views_and_validates_view_count(self):
        destination = self.root / "NUS22.npz"
        fields = {
            "labels": np.repeat((3, 7), 8),
            "view_0": np.zeros((16, 3)),
            "view_1": np.ones((16, 8)),
        }
        np.savez(destination, n_views=2, **fields)
        bundle = load_dataset("nus22", data_root=self.root)
        self.assertEqual(bundle.input_dims, (3, 8))
        self.assertEqual(bundle.class_values, (3, 7))
        np.savez(destination, n_views=3, **fields)
        with self.assertRaisesRegex(ValueError, "n_views"):
            load_dataset("nus22", data_root=self.root)

    def test_caltech256_loads_published_mat_layout(self):
        labels = np.repeat((1, 4, 257), 5)
        views = np.empty((1, 3), dtype=object)
        for index, width in enumerate((4, 6, 8)):
            views[0, index] = np.broadcast_to(labels[:, None], (len(labels), width)).copy()
        savemat(self.root / "Caltech256_fea.mat", {"X": views, "gnd": labels[:, None]})
        bundle = load_dataset("Caltech-256", data_root=self.root, standardize=False)
        self.assertEqual(bundle.input_dims, (4, 6, 8))
        self.assertEqual(bundle.class_values, (1, 4, 257))
        for split in (bundle.train, bundle.val, bundle.test):
            np.testing.assert_array_equal(split.views[0][:, 0], np.asarray(bundle.class_values)[split.labels])

    def test_caltech256_prepares_same_features_from_directory_zip_and_tar(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required for raw image preprocessing")

        images = self.root / "256_ObjectCategories"
        paths = []
        for label, category in ((1, "001.example"), (257, "257.clutter")):
            folder = images / category
            folder.mkdir(parents=True)
            for sample in range(1, 5):
                path = folder / f"{label:03d}_{sample:04d}.jpg"
                Image.new("RGB", (27, 31), (label % 255, sample * 35, 120)).save(path)
                paths.append(path)
        zip_path = self.root / "Caltech256-images.zip"
        tar_path = self.root / "256_ObjectCategories.tar"
        with ZipFile(zip_path, "w") as zip_file, tarfile.open(tar_path, "w") as tar_file:
            for path in reversed(paths):
                name = path.relative_to(self.root).as_posix()
                zip_file.write(path, name)
                tar_file.add(path, arcname=name)

        reference = self.root / "from-folder.npz"
        self.assertEqual(prepare(images, reference), (8, 2))
        with self.assertRaises(FileExistsError):
            prepare(images, reference)
        with np.load(reference, allow_pickle=False) as first:
            for path in (zip_path, tar_path):
                output = path.with_suffix(".npz")
                self.assertEqual(prepare(path, output), (8, 2))
                with np.load(output, allow_pickle=False) as actual:
                    for key in first.files:
                        np.testing.assert_array_equal(first[key], actual[key])
                bundle = load_dataset("caltech256", output)
                self.assertEqual(bundle.input_dims, (48, 324, 256))
                self.assertEqual(bundle.class_values, (1, 257))


if __name__ == "__main__":
    unittest.main()
