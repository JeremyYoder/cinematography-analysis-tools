import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory

class TestUtils(unittest.TestCase):
    @patch("cinematography_tools.utils.Path.rglob")
    @patch("cinematography_tools.utils.Path.is_dir")
    def test_discover_images_recursive(self, mock_is_dir, mock_rglob):
        mock_is_dir.return_value = True

        # Mock Path objects with different extensions
        mock_jpg = MagicMock(spec=Path)
        mock_jpg.is_file.return_value = True
        mock_jpg.suffix = ".jpg"
        mock_jpg.__lt__.return_value = True

        mock_png = MagicMock(spec=Path)
        mock_png.is_file.return_value = True
        mock_png.suffix = ".png"
        mock_png.__lt__.return_value = False

        mock_txt = MagicMock(spec=Path)
        mock_txt.is_file.return_value = True
        mock_txt.suffix = ".txt"

        mock_dir = MagicMock(spec=Path)
        mock_dir.is_file.return_value = False
        mock_dir.suffix = ".jpg" # Should be filtered out because it's not a file

        mock_rglob.return_value = [mock_jpg, mock_png, mock_txt, mock_dir]

        images = discover_images(Path("fake_dir"), recursive=True)

        self.assertEqual(len(images), 2)
        self.assertIn(mock_jpg, images)
        self.assertIn(mock_png, images)
        self.assertNotIn(mock_txt, images)
        self.assertNotIn(mock_dir, images)

    @patch("cinematography_tools.utils.Path.mkdir")
    def test_ensure_directory(self, mock_mkdir):
        path = ensure_directory(Path("fake_dir"))

        self.assertIsInstance(path, Path)
        mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)

if __name__ == '__main__':
    unittest.main()
