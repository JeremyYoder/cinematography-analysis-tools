import unittest
import tempfile
import os
from pathlib import Path

from cinematography_tools.utils import (
    discover_images,
    ensure_directory,
    validate_path_exists
)

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_discover_images(self):
        # Create some images
        (self.dir_path / "test1.jpg").touch()
        (self.dir_path / "test2.PNG").touch()
        (self.dir_path / "not_image.txt").touch()

        # Create subfolder
        sub_dir = self.dir_path / "sub"
        sub_dir.mkdir()
        (sub_dir / "test3.webp").touch()

        # Test recursive
        images = discover_images(self.dir_path, recursive=True)
        self.assertEqual(len(images), 3)
        self.assertIn(self.dir_path / "test1.jpg", images)
        self.assertIn(self.dir_path / "test2.PNG", images)
        self.assertIn(sub_dir / "test3.webp", images)

        # Test non-recursive
        images_non_rec = discover_images(self.dir_path, recursive=False)
        self.assertEqual(len(images_non_rec), 2)
        self.assertIn(self.dir_path / "test1.jpg", images_non_rec)

    def test_discover_images_invalid_dir(self):
        with self.assertRaises(FileNotFoundError):
            discover_images(self.dir_path / "non_existent")

    def test_ensure_directory(self):
        new_dir = self.dir_path / "new_dir"
        self.assertFalse(new_dir.exists())
        ensured = ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertEqual(ensured, new_dir)

        # Calling again should not raise error
        ensure_directory(new_dir)

    def test_validate_path_exists(self):
        file_path = self.dir_path / "test_file.txt"
        file_path.touch()

        valid = validate_path_exists(file_path)
        self.assertEqual(valid, file_path)

        with self.assertRaises(FileNotFoundError):
            validate_path_exists(self.dir_path / "does_not_exist")

if __name__ == "__main__":
    unittest.main()
