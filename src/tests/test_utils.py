import unittest
import os
import tempfile
from pathlib import Path

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def test_ensure_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_dir = Path(tmpdir) / "new_dir"
            ensure_directory(test_dir)
            self.assertTrue(test_dir.exists())
            self.assertTrue(test_dir.is_dir())

    def test_validate_path_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.touch()

            validated = validate_path_exists(test_file)
            self.assertEqual(validated, test_file)

            with self.assertRaises(FileNotFoundError):
                validate_path_exists(Path(tmpdir) / "missing.txt")

    def test_discover_images(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)

            # Create some files
            (base_dir / "test1.jpg").touch()
            (base_dir / "test2.png").touch()
            (base_dir / "test3.txt").touch() # Not an image

            sub_dir = base_dir / "sub"
            sub_dir.mkdir()
            (sub_dir / "test4.webp").touch()

            # Non-recursive
            images = discover_images(base_dir, recursive=False)
            self.assertEqual(len(images), 2)
            self.assertTrue(any(f.name == "test1.jpg" for f in images))
            self.assertTrue(any(f.name == "test2.png" for f in images))

            # Recursive
            images = discover_images(base_dir, recursive=True)
            self.assertEqual(len(images), 3)
            self.assertTrue(any(f.name == "test4.webp" for f in images))

if __name__ == '__main__':
    unittest.main()
