import io
import unittest

from PIL import Image

from app.predict import decode_crop, summarize_predictions


class PredictionTests(unittest.TestCase):
    def test_crop_decoding_normalizes_to_rgb(self):
        source = io.BytesIO()
        Image.new("L", (31, 24), 80).save(source, "PNG")
        image = decode_crop(source.getvalue())
        self.assertEqual((image.mode, image.size), ("RGB", (31, 24)))

    def test_invalid_input_fails_with_clear_error(self):
        with self.assertRaisesRegex(ValueError, "ảnh"):
            decode_crop(b"not an image")

    def test_outputs_ranked_vietnamese_labels(self):
        classes = [{"code": "P.102", "name_vi": "Cấm đi ngược chiều"},
                   {"code": "W.233", "name_vi": "Nguy hiểm khác"}]
        rows = summarize_predictions([.2, .8], classes)
        self.assertEqual([row["code"] for row in rows], ["W.233", "P.102"])
        self.assertEqual(rows[0]["name_vi"], "Nguy hiểm khác")
