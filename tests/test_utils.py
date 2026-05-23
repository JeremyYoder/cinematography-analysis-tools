import unittest
from pathlib import Path
import tempfile
import shutil
import sys
import os

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_discover_images(self):
        # Create some fake files
        Path(self.test_dir, "image1.jpg").touch()
        Path(self.test_dir, "image2.png").touch()
        Path(self.test_dir, "not_image.txt").touch()

        subdir = Path(self.test_dir, "subdir")
        subdir.mkdir()
        Path(subdir, "image3.jpeg").touch()

        images = discover_images(Path(self.test_dir), recursive=True)
        self.assertEqual(len(images), 3)

        images_non_recursive = discover_images(Path(self.test_dir), recursive=False)
        self.assertEqual(len(images_non_recursive), 2)

    def test_ensure_directory(self):
        new_dir = Path(self.test_dir, "new_folder")
        self.assertFalse(new_dir.exists())

        returned_dir = ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertEqual(returned_dir, new_dir)

    def test_validate_path_exists(self):
        existing_file = Path(self.test_dir, "file.txt")
        existing_file.touch()

        # Should not raise
        validated = validate_path_exists(existing_file)
        self.assertEqual(validated, existing_file)

        # Should raise
        with self.assertRaises(FileNotFoundError):
            validate_path_exists(Path(self.test_dir, "does_not_exist.txt"))

if __name__ == '__main__':
    unittest.main()
