import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.skin_gate import _compute_knn_ood_features, train_skin_gate


class SkinGateTests(unittest.TestCase):
    def test_training_reports_invalid_splits_before_extracting_features(self):
        for label, missing_split, count in (("human-skin", "val", 0), ("non-skin", "test", 0), ("non-skin", "train", 2)):
            with self.subTest(label=label, split=missing_split), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for category in ("human-skin", "non-skin"):
                    for split, minimum in (("train", 3), ("val", 1), ("test", 1)):
                        directory = root / category / split
                        if category == "human-skin":
                            directory /= "skin"
                        directory.mkdir(parents=True)
                        num_files = count if (category, split) == (label, missing_split) else minimum
                        for index in range(num_files):
                            (directory / f"{index}.png").touch()

                output = root / "models"
                with self.assertRaisesRegex(ValueError, f"{label} images for '{missing_split}'.*found {count}"):
                    train_skin_gate(root / "human-skin", root / "non-skin", output)
                self.assertFalse(output.exists())

    def test_small_reference_bank_excludes_self_from_neighbor_average(self):
        embeddings = np.eye(3, dtype=np.float32)
        centroid = np.ones(3, dtype=np.float32) / np.sqrt(3)
        features = _compute_knn_ood_features(embeddings, embeddings, centroid, exclude_self=True)
        np.testing.assert_array_equal(features[:, :2], np.zeros((3, 2)))
