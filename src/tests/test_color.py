import numpy as np
import pytest
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

def test_rgb_to_lab():
    # Test black
    rgb = np.array([[0, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [0, 0, 0], atol=1.0)

    # Test white
    rgb = np.array([[255, 255, 255]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [100, 0, 0], atol=1.0)

    # Test red (around L=53, a=80, b=67 for sRGB red)
    rgb = np.array([[255, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [53.24, 80.09, 67.20], atol=2.0)

def test_lab_to_rgb():
    # Test black
    lab = np.array([[0, 0, 0]], dtype=np.float64)
    rgb = lab_to_rgb(lab)
    assert np.allclose(rgb[0], [0, 0, 0], atol=1.0)

    # Test white
    lab = np.array([[100, 0, 0]], dtype=np.float64)
    rgb = lab_to_rgb(lab)
    assert np.allclose(rgb[0], [255, 255, 255], atol=1.0)

    # Test roundtrip
    original_rgb = np.array([[128, 64, 200], [255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    lab = rgb_to_lab(original_rgb)
    recovered_rgb = lab_to_rgb(lab)
    assert np.allclose(original_rgb, recovered_rgb, atol=2.0)

def test_extract_palette():
    # Create a simple image with 3 distinct solid color blocks (red, green, blue)
    # Using 'lime' for pure green (0, 255, 0) as noted in memory
    img_array = np.zeros((300, 100, 3), dtype=np.uint8)
    img_array[0:100, :] = [255, 0, 0]    # Red
    img_array[100:200, :] = [0, 255, 0]  # Green (Lime)
    img_array[200:300, :] = [0, 0, 255]  # Blue

    img = Image.fromarray(img_array)

    palette = extract_palette(img, n_colors=3, max_iterations=10)

    assert len(palette) == 3

    # Extract just the RGB tuples for easy checking, allowing for off-by-one
    extracted_rgbs = [p['rgb'] for p in palette]

    # We expect roughly [255, 0, 0], [0, 255, 0], and [0, 0, 255]
    def rgb_in_palette(target_rgb, palette_rgbs, atol=2):
        for rgb in palette_rgbs:
            if np.allclose(target_rgb, rgb, atol=atol):
                return True
        return False

    assert rgb_in_palette([255, 0, 0], extracted_rgbs), "Red not found in palette"
    assert rgb_in_palette([0, 255, 0], extracted_rgbs), "Green not found in palette"
    assert rgb_in_palette([0, 0, 255], extracted_rgbs), "Blue not found in palette"

    # Check that percentages are roughly equal (~33.3% each)
    for p in palette:
        assert 30.0 <= p['percentage'] <= 36.0
