import tempfile
from pathlib import Path
from cinematography_tools.utils import discover_images, ensure_directory

def test_ensure_directory():
    with tempfile.TemporaryDirectory() as tmp_dir:
        new_dir = Path(tmp_dir) / "test_dir"
        assert not new_dir.exists()
        result = ensure_directory(new_dir)
        assert new_dir.exists()
        assert result == new_dir

def test_discover_images():
    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir)

        # Create some files
        (base / "test1.jpg").touch()
        (base / "test2.png").touch()
        (base / "not_an_image.txt").touch()

        sub_dir = base / "subdir"
        sub_dir.mkdir()
        (sub_dir / "test3.jpeg").touch()

        # Test non-recursive
        images = discover_images(base, recursive=False)
        assert len(images) == 2
        assert base / "test1.jpg" in images
        assert base / "test2.png" in images

        # Test recursive
        images_rec = discover_images(base, recursive=True)
        assert len(images_rec) == 3
        assert sub_dir / "test3.jpeg" in images_rec
