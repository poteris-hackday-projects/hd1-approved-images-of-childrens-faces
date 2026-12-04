"""Image validation tests; no model weights or network required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from face_check import _load_rgb, analyse


class ImageValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "upload.jpg"
        self.models = Mock()

    def assert_rejected(self, message):
        result = analyse(self.models, self.path)
        self.assertIsNotNone(result.error)
        self.assertIn(message, result.error)
        self.assertFalse(result.face_found)
        self.models.find_face.assert_not_called()

    def test_valid_formats_regardless_of_extension(self):
        for image_format in ("JPEG", "PNG", "WEBP"):
            with self.subTest(image_format=image_format):
                Image.new("RGB", (20, 10)).save(self.path, format=image_format)
                self.assertEqual(_load_rgb(self.path).shape, (10, 20, 3))

    def test_empty_file(self):
        self.path.touch()
        self.assert_rejected("corrupt or incomplete")

    def test_text_disguised_as_jpeg(self):
        self.path.write_text("not an image")
        self.assert_rejected("corrupt or incomplete")

    def test_corrupt_png_checksum(self):
        Image.new("RGB", (20, 10)).save(self.path, format="PNG")
        data = bytearray(self.path.read_bytes())
        data[29] ^= 1  # Invalid IHDR checksum.
        self.path.write_bytes(data)
        self.assert_rejected("corrupt or incomplete")

    def test_truncated_jpeg(self):
        Image.new("RGB", (100, 100)).save(self.path, format="JPEG")
        self.path.write_bytes(self.path.read_bytes()[:-30])
        self.assert_rejected("corrupt or incomplete")

    def test_unsupported_still_image(self):
        Image.new("RGB", (20, 10)).save(self.path, format="BMP")
        self.assert_rejected("Unsupported image format")

    def test_animations(self):
        for image_format in ("GIF", "PNG", "WEBP"):
            with self.subTest(image_format=image_format):
                frames = [Image.new("RGB", (20, 10), colour) for colour in ("red", "blue")]
                frames[0].save(self.path, format=image_format, save_all=True,
                               append_images=frames[1:], duration=100, loop=0)
                self.assert_rejected("Animated images")

    def test_valid_image_still_reaches_detector(self):
        Image.new("RGB", (20, 10)).save(self.path, format="PNG")
        self.models.find_face.return_value = None
        result = analyse(self.models, self.path)
        self.assertIsNone(result.error)
        self.models.find_face.assert_called_once()


if __name__ == "__main__":
    unittest.main()
