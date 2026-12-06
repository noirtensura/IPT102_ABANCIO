import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

from ml.local_datasets import load_bite_splits, research_skin_splits


class LocalDatasetTests(unittest.TestCase):
    def test_duplicates_stay_in_the_highest_priority_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def image(seed):
                generator = random.Random(seed)
                return Image.frombytes("RGB", (32, 32), generator.randbytes(32 * 32 * 3))

            def save(relative, photo):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                photo.save(path)
                return path

            repeated = image(1)
            save("bite_dataset/train/ants/copy.png", repeated)
            held_out = save("bite_dataset_fst/test/ants/variant.png", ImageOps.mirror(repeated))
            ant = save("bite_dataset/train/ants/unique.png", image(2))
            mosquito = save("bite_dataset_fst/train/mosquitos/unique.png", image(3))
            validation = save("bite_dataset/validation/mosquitos/validation.png", image(4))

            splits = load_bite_splits(root)
            self.assertEqual({photo.path: photo.label for photo in splits["train"]}, {
                ant: "ant_bite",
                mosquito: "mosquito_bite",
            })
            self.assertEqual([photo.path for photo in splits["val"]], [validation])
            self.assertEqual([photo.path for photo in splits["test"]], [held_out])

            ddi_test = save("ddi_dataset/validation/Malignant/held-out.png", image(5))
            save("ddi_dataset/train/Benign/copy.png", image(5))
            ddi_train = save("ddi_dataset/train/Benign/training.png", image(6))
            skin_paths, ddi_counts = research_skin_splits(root)
            self.assertEqual(ddi_counts, {"train": 1, "test": 1})
            self.assertEqual(set(skin_paths["train"]), {ant, mosquito, ddi_train})
            self.assertEqual(set(skin_paths["test"]), {held_out, ddi_test})
