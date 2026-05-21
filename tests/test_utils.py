import pytest
from pathlib import Path
from cinematography_tools.utils import ensure_directory, validate_path_exists

def test_ensure_directory(tmp_path):
    d = tmp_path / "new_dir"
    assert not d.exists()
    res = ensure_directory(d)
    assert d.exists()
    assert d.is_dir()
    assert res == d

def test_validate_path_exists(tmp_path):
    d = tmp_path / "existing_dir"
    d.mkdir()
    res = validate_path_exists(d)
    assert res == d

    with pytest.raises(FileNotFoundError):
        validate_path_exists(tmp_path / "non_existing")
