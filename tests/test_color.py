import pytest
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile
import os

from cinematography_tools.color import (
    rgb_to_lab,
    lab_to_rgb,
    extract_palette,
    extract_palettes_batch
)

def test_rgb_to_lab_and_back():
    """Test converting from RGB to LAB and back gives roughly the same result."""
    # Test with some random colors
    rgb_original = np.array([
        [255, 0, 0],     # Red
        [0, 255, 0],     # Green
        [0, 0, 255],     # Blue
        [255, 255, 255], # White
        [0, 0, 0],       # Black
        [128, 128, 128]  # Gray
    ], dtype=np.uint8)

    lab = rgb_to_lab(rgb_original)

    assert lab.shape == rgb_original.shape

    rgb_restored = lab_to_rgb(lab)

    assert rgb_restored.shape == rgb_original.shape
    assert rgb_restored.dtype == np.uint8

    # Allow small precision errors (e.g. off by 1 in uint8)
    diff = np.abs(rgb_original.astype(np.int16) - rgb_restored.astype(np.int16))
    assert np.all(diff <= 1)

def test_extract_palette_numpy_array():
    """Test palette extraction using a numpy array."""
    # Create a simple 10x10 image with 2 colors
    img_data = np.zeros((10, 10, 3), dtype=np.uint8)
    img_data[:, :5] = [255, 0, 0]  # Left half red
    img_data[:, 5:] = [0, 0, 255]  # Right half blue

    palette = extract_palette(img_data, n_colors=2)

    assert len(palette) == 2
    for color in palette:
        assert "rgb" in color
        assert "lab" in color
        assert "hex" in color
        assert "percentage" in color
        # percentage should be around 50%
        assert 45.0 <= color["percentage"] <= 55.0

def test_extract_palette_pil_image():
    """Test palette extraction using a PIL image."""
    img = Image.new('RGB', (20, 20), color='red')

    palette = extract_palette(img, n_colors=1)

    assert len(palette) == 1
    assert palette[0]["percentage"] == 100.0

    # The hex color from CIELAB conversion might not be perfect #ff0000
    assert palette[0]["hex"][:3] in ["#ff", "#fe", "#fd"]

def test_extract_palettes_batch():
    """Test extracting palettes from a list of paths."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        img1_path = tmp_path / "img1.png"
        img2_path = tmp_path / "img2.png"

        Image.new('RGB', (10, 10), color='red').save(img1_path)
        Image.new('RGB', (10, 10), color='blue').save(img2_path)

        results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

        assert len(results) == 2

        # Order should be preserved
        assert results[0]["file"] == "img1.png"
        assert len(results[0]["palette"]) == 1
        assert results[0]["palette"][0]["hex"][:3] in ["#ff", "#fe", "#fd"]

        assert results[1]["file"] == "img2.png"
        assert len(results[1]["palette"]) == 1
        assert results[1]["palette"][0]["hex"] in ["#0000ff", "#0000fe", "#0000fd"]
