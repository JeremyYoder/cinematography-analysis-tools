import unittest
import tempfile
import os
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.test_dir.name)

        # Create some dummy images
        (self.dir_path / "img1.jpg").touch()
        (self.dir_path / "img2.png").touch()
        (self.dir_path / "not_an_image.txt").touch()

        # Create a subdir
        self.subdir_path = self.dir_path / "subdir"
        self.subdir_path.mkdir()
        (self.subdir_path / "img3.JPEG").touch()

    def tearDown(self):
        self.test_dir.cleanup()

    def test_discover_images_non_recursive(self):
        images = discover_images(self.dir_path, recursive=False)
        self.assertEqual(len(images), 2)
        names = [p.name for p in images]
        self.assertIn("img1.jpg", names)
        self.assertIn("img2.png", names)

    def test_discover_images_recursive(self):
        images = discover_images(self.dir_path, recursive=True)
        self.assertEqual(len(images), 3)
        names = [p.name for p in images]
        self.assertIn("img3.JPEG", names)

    def test_ensure_directory(self):
        new_dir = self.dir_path / "new_dir"
        self.assertFalse(new_dir.exists())
        ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertTrue(new_dir.is_dir())

    def test_validate_path_exists(self):
        valid_path = validate_path_exists(self.dir_path)
        self.assertEqual(valid_path, self.dir_path)

        with self.assertRaises(FileNotFoundError):
            validate_path_exists(self.dir_path / "non_existent.jpg")

if __name__ == '__main__':
    unittest.main()
