import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile
import os

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def test_ensure_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target_dir = Path(tmpdir) / "new_dir"
            self.assertFalse(target_dir.exists())

            result = ensure_directory(target_dir)

            self.assertTrue(target_dir.exists())
            self.assertEqual(result, target_dir)

            # Test exist_ok=True
            result = ensure_directory(target_dir)
            self.assertEqual(result, target_dir)

    def test_discover_images_invalid_directory(self):
        with self.assertRaises(FileNotFoundError):
            discover_images(Path("/nonexistent_directory_fake_path"))

    def test_discover_images_recursive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)

            # Create some dummy image files
            (base_dir / "img1.jpg").touch()
            (base_dir / "img2.PNG").touch()
            (base_dir / "not_an_image.txt").touch()

            sub_dir = base_dir / "subdir"
            sub_dir.mkdir()
            (sub_dir / "img3.jpeg").touch()

            images = discover_images(base_dir, recursive=True)
            self.assertEqual(len(images), 3)

            expected_names = {"img1.jpg", "img2.PNG", "img3.jpeg"}
            found_names = {img.name for img in images}
            self.assertEqual(found_names, expected_names)

    def test_discover_images_non_recursive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)

            (base_dir / "img1.jpg").touch()

            sub_dir = base_dir / "subdir"
            sub_dir.mkdir()
            (sub_dir / "img2.jpg").touch()

            images = discover_images(base_dir, recursive=False)
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0].name, "img1.jpg")

    def test_validate_path_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            valid_path = Path(tmpdir)
            result = validate_path_exists(valid_path)
            self.assertEqual(result, valid_path)

        with self.assertRaises(FileNotFoundError):
            validate_path_exists(Path("/nonexistent_directory_fake_path"))

if __name__ == '__main__':
    unittest.main()
