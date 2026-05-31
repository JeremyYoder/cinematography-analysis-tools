import unittest
import tempfile
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils(unittest.TestCase):
    def test_ensure_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target_dir = Path(tmpdir) / "new_dir"
            self.assertFalse(target_dir.exists())

            result = ensure_directory(target_dir)
            self.assertTrue(result.exists())
            self.assertEqual(result, target_dir)

    def test_discover_images(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)

            # Create some dummy files
            (base_dir / "image1.jpg").touch()
            (base_dir / "image2.PNG").touch()
            (base_dir / "document.txt").touch()

            sub_dir = base_dir / "subdir"
            sub_dir.mkdir()
            (sub_dir / "image3.jpeg").touch()

            # Test recursive
            images = discover_images(base_dir, recursive=True)
            self.assertEqual(len(images), 3)
            self.assertIn(base_dir / "image1.jpg", images)
            self.assertIn(base_dir / "image2.PNG", images)
            self.assertIn(sub_dir / "image3.jpeg", images)

            # Test non-recursive
            images_shallow = discover_images(base_dir, recursive=False)
            self.assertEqual(len(images_shallow), 2)
            self.assertNotIn(sub_dir / "image3.jpeg", images_shallow)

    def test_validate_path_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            existing_path = Path(tmpdir)
            self.assertEqual(validate_path_exists(existing_path), existing_path)

            non_existing_path = Path(tmpdir) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                validate_path_exists(non_existing_path)

if __name__ == "__main__":
    unittest.main()
