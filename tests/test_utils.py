import unittest
import os
import tempfile
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.test_dir.name)

        # Create some dummy files
        (self.dir_path / 'img1.jpg').touch()
        (self.dir_path / 'img2.PNG').touch()
        (self.dir_path / 'doc.txt').touch()

        sub_dir = self.dir_path / 'subdir'
        sub_dir.mkdir()
        (sub_dir / 'img3.jpeg').touch()

    def tearDown(self):
        self.test_dir.cleanup()

    def test_discover_images_recursive(self):
        images = discover_images(self.dir_path, recursive=True)
        self.assertEqual(len(images), 3)
        self.assertTrue(any('img1.jpg' in str(p) for p in images))
        self.assertTrue(any('img2.PNG' in str(p) for p in images))
        self.assertTrue(any('img3.jpeg' in str(p) for p in images))
        self.assertFalse(any('doc.txt' in str(p) for p in images))

    def test_discover_images_non_recursive(self):
        images = discover_images(self.dir_path, recursive=False)
        self.assertEqual(len(images), 2)
        self.assertTrue(any('img1.jpg' in str(p) for p in images))
        self.assertTrue(any('img2.PNG' in str(p) for p in images))
        self.assertFalse(any('img3.jpeg' in str(p) for p in images))

    def test_ensure_directory(self):
        new_dir = self.dir_path / 'new_dir' / 'nested'
        self.assertFalse(new_dir.exists())
        ensure_directory(new_dir)
        self.assertTrue(new_dir.exists())
        self.assertTrue(new_dir.is_dir())

    def test_validate_path_exists(self):
        existing_path = self.dir_path / 'img1.jpg'
        result = validate_path_exists(existing_path)
        self.assertEqual(result, existing_path)

        with self.assertRaises(FileNotFoundError):
            validate_path_exists(self.dir_path / 'nonexistent.txt')

if __name__ == '__main__':
    unittest.main()
