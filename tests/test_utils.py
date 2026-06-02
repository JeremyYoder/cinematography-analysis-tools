import unittest
from pathlib import Path
import tempfile
import os
import shutil

from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory structure for testing
        self.test_dir = Path(tempfile.mkdtemp())

        # Create some dummy files
        (self.test_dir / "image1.jpg").touch()
        (self.test_dir / "image2.PNG").touch()
        (self.test_dir / "document.txt").touch()

        # Create a subdirectory with an image
        self.sub_dir = self.test_dir / "sub"
        self.sub_dir.mkdir()
        (self.sub_dir / "image3.jpeg").touch()

    def tearDown(self):
        # Clean up
        shutil.rmtree(self.test_dir)

    def test_discover_images(self):
        # Test recursive
        all_images = discover_images(self.test_dir, recursive=True)
        self.assertEqual(len(all_images), 3)

        # Mocking __lt__ for paths is annoying, so we just check names
        names = [p.name for p in all_images]
        self.assertIn("image1.jpg", names)
        self.assertIn("image2.PNG", names)
        self.assertIn("image3.jpeg", names)
        self.assertNotIn("document.txt", names)

        # Test non-recursive
        top_images = discover_images(self.test_dir, recursive=False)
        self.assertEqual(len(top_images), 2)
        top_names = [p.name for p in top_images]
        self.assertIn("image1.jpg", top_names)
        self.assertIn("image2.PNG", top_names)
        self.assertNotIn("image3.jpeg", top_names)

    def test_ensure_directory(self):
        new_dir_path = self.test_dir / "new_dir" / "nested"

        # Initially doesn't exist
        self.assertFalse(new_dir_path.exists())

        # Create it
        created_path = ensure_directory(new_dir_path)

        # Now it exists and is a dir
        self.assertTrue(new_dir_path.exists())
        self.assertTrue(new_dir_path.is_dir())
        self.assertEqual(created_path, new_dir_path)

        # Calling again doesn't fail (exist_ok=True)
        ensure_directory(new_dir_path)

    def test_validate_path_exists(self):
        # Existing path
        existing_file = self.test_dir / "image1.jpg"
        validated = validate_path_exists(existing_file)
        self.assertEqual(validated, existing_file)

        # Non-existing path
        non_existing = self.test_dir / "does_not_exist.txt"
        with self.assertRaises(FileNotFoundError):
            validate_path_exists(non_existing)

if __name__ == '__main__':
    unittest.main()
