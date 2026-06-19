import unittest
import tempfile
import os
from pathlib import Path

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.test_dir.name)

        # Create some dummy files
        (self.base_path / "img1.jpg").touch()
        (self.base_path / "img2.PNG").touch()
        (self.base_path / "doc.txt").touch()

        self.sub_dir = self.base_path / "subdir"
        self.sub_dir.mkdir()
        (self.sub_dir / "img3.jpeg").touch()

    def tearDown(self):
        self.test_dir.cleanup()

    def test_discover_images_non_recursive(self):
        images = discover_images(self.base_path, recursive=False)
        self.assertEqual(len(images), 2)
        names = [p.name for p in images]
        self.assertIn("img1.jpg", names)
        self.assertIn("img2.PNG", names)

    def test_discover_images_recursive(self):
        images = discover_images(self.base_path, recursive=True)
        self.assertEqual(len(images), 3)
        names = [p.name for p in images]
        self.assertIn("img1.jpg", names)
        self.assertIn("img2.PNG", names)
        self.assertIn("img3.jpeg", names)

    def test_ensure_directory(self):
        new_dir = self.base_path / "new_folder"
        self.assertFalse(new_dir.exists())
        ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertTrue(new_dir.is_dir())

    def test_validate_path_exists(self):
        valid_path = self.base_path / "img1.jpg"
        invalid_path = self.base_path / "missing.jpg"

        result = validate_path_exists(valid_path)
        self.assertEqual(result, valid_path)

        with self.assertRaises(FileNotFoundError):
            validate_path_exists(invalid_path)
