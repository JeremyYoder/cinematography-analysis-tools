import numpy as np
import pytest
from PIL import Image
from pathlib import Path
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

def test_rgb_to_lab_and_back():
    # Test black, white, red, green, blue
    rgb = np.array([
        [0, 0, 0],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
    ], dtype=np.uint8)

    lab = rgb_to_lab(rgb)
    rgb_restored = lab_to_rgb(lab)

    np.testing.assert_allclose(rgb, rgb_restored, atol=2)

def test_extract_palette():
    # Create a 10x10 image with half red, half blue
    img_data = np.zeros((10, 10, 3), dtype=np.uint8)
    img_data[:5, :] = [255, 0, 0]
    img_data[5:, :] = [0, 0, 255]

    img = Image.fromarray(img_data)

    # Extract 2 colors
    palette = extract_palette(img, n_colors=2, sample_size=100)

    assert len(palette) == 2
    # The two dominant colors should be red and blue
    hex_colors = set([c["hex"] for c in palette])
    assert "#ff0000" in hex_colors
    assert "#0000ff" in hex_colors

def test_extract_palettes_batch(tmp_path):
    # Create two temporary images
    img1_path = tmp_path / "img1.png"
    img2_path = tmp_path / "img2.jpg"

    Image.fromarray(np.full((10, 10, 3), 255, dtype=np.uint8)).save(img1_path)
    Image.fromarray(np.full((10, 10, 3), 0, dtype=np.uint8)).save(img2_path)

    results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

    assert len(results) == 2
    assert results[0]["file"] == "img1.png"
    assert results[1]["file"] == "img2.jpg"
    assert len(results[0]["palette"]) == 1
    assert len(results[1]["palette"]) == 1
    assert results[0]["palette"][0]["hex"] == "#ffffff"
    assert results[1]["palette"][0]["hex"] == "#000000"
