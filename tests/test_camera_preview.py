import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import app as server
from ml.features import pattern_bounds


class CameraPreviewTests(unittest.TestCase):
    def test_bounds_are_padded_and_clipped_to_the_square(self):
        mask = np.zeros((100, 100), dtype=bool)
        self.assertIsNone(pattern_bounds(mask))
        mask[0:5, 92:98] = True
        self.assertEqual(pattern_bounds(mask), [0.87, 0.0, 1.0, 0.1])

    def test_live_frame_uses_the_model_without_saving_to_history(self):
        jpeg = io.BytesIO()
        Image.new("RGB", (64, 64)).save(jpeg, format="JPEG")
        result = {"is_human_skin": True, "predicted_class": "ant_bite", "confidence": 64, "box": [0.2, 0.3, 0.5, 0.6]}
        with server.app.test_client() as client, patch.object(server, "predictor") as predictor, \
                patch.object(server, "_get_db") as history, patch.object(server, "_save_thumbnail") as thumbnail:
            predictor.is_camera_ready = True
            predictor.predict.return_value = result
            response = client.post("/api/camera-preview", data=jpeg.getvalue(), content_type="image/jpeg")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json, result)
            self.assertEqual(predictor.predict.call_args.kwargs, {"preview": True})
            history.assert_not_called()
            thumbnail.assert_not_called()

            invalid = client.post("/api/camera-preview", data=b"bad frame", content_type="image/jpeg")
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(predictor.predict.call_count, 1)
