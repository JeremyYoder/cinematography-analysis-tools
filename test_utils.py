import os
import shutil
import tempfile
import unittest
from pathlib import Path

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.test_dir)

    def test_discover_images_recursive(self):
        # Create some files
        p1 = Path(self.test_dir) / "image1.jpg"
        p1.touch()
        p2 = Path(self.test_dir) / "not_image.txt"
        p2.touch()

        subdir = Path(self.test_dir) / "subdir"
        subdir.mkdir()
        p3 = subdir / "image2.PNG"
        p3.touch()

        images = discover_images(self.test_dir, recursive=True)
        self.assertEqual(len(images), 2)
        self.assertIn(p1, images)
        self.assertIn(p3, images)

    def test_discover_images_non_recursive(self):
        # Create some files
        p1 = Path(self.test_dir) / "image1.jpg"
        p1.touch()

        subdir = Path(self.test_dir) / "subdir"
        subdir.mkdir()
        p3 = subdir / "image2.png"
        p3.touch()

        images = discover_images(self.test_dir, recursive=False)
        self.assertEqual(len(images), 1)
        self.assertIn(p1, images)

    def test_discover_images_invalid_dir(self):
        with self.assertRaises(FileNotFoundError):
            discover_images(Path(self.test_dir) / "non_existent_dir")

    def test_ensure_directory(self):
        new_dir = Path(self.test_dir) / "new_dir" / "nested"
        self.assertFalse(new_dir.exists())

        returned_path = ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertEqual(returned_path, new_dir)

        # Test existing dir
        returned_path2 = ensure_directory(new_dir)
        self.assertEqual(returned_path2, new_dir)

    def test_validate_path_exists_valid(self):
        p1 = Path(self.test_dir) / "file.txt"
        p1.touch()

        returned_path = validate_path_exists(p1)
        self.assertEqual(returned_path, p1)
        self.assertIsInstance(returned_path, Path)

    def test_validate_path_exists_invalid(self):
        p1 = Path(self.test_dir) / "non_existent.txt"
        with self.assertRaises(FileNotFoundError):
            validate_path_exists(p1)

if __name__ == "__main__":
    unittest.main()
