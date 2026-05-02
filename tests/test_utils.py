import pytest
import tempfile
import shutil
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory, validate_path_exists

class TestUtils:
    def setup_method(self):
        self.test_dir = tempfile.mkdtemp()
        self.base_path = Path(self.test_dir)

    def teardown_method(self):
        shutil.rmtree(self.test_dir)

    def test_discover_images(self):
        # Create some files
        (self.base_path / "img1.jpg").touch()
        (self.base_path / "img2.PNG").touch()
        (self.base_path / "not_image.txt").touch()

        sub_dir = self.base_path / "subdir"
        sub_dir.mkdir()
        (sub_dir / "img3.jpeg").touch()

        # Test recursive
        images = discover_images(self.base_path, recursive=True)
        assert len(images) == 3

        # Test non-recursive
        images_non_rec = discover_images(self.base_path, recursive=False)
        assert len(images_non_rec) == 2

    def test_ensure_directory(self):
        new_dir = self.base_path / "new" / "nested" / "dir"
        assert not new_dir.exists()

        result = ensure_directory(new_dir)
        assert result == new_dir
        assert new_dir.exists()
        assert new_dir.is_dir()

        # Should not raise error if exists
        ensure_directory(new_dir)

    def test_validate_path_exists(self):
        valid_file = self.base_path / "valid.txt"
        valid_file.touch()

        # Should return Path object and not raise
        result = validate_path_exists(valid_file)
        assert isinstance(result, Path)
        assert result == valid_file

        # Should raise FileNotFoundError for non-existent
        invalid_file = self.base_path / "invalid.txt"
        with pytest.raises(FileNotFoundError):
            validate_path_exists(invalid_file)
