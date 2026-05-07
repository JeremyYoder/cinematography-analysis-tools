import pytest
import numpy as np
from PIL import Image
from src.cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

def test_rgb_to_lab():
    # Test black and white
    rgb = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)

    assert lab.shape == (2, 3)
    # L for black should be near 0, white near 100
    assert np.isclose(lab[0, 0], 0.0, atol=1.0)
    assert np.isclose(lab[1, 0], 100.0, atol=1.0)

def test_lab_to_rgb():
    lab = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    rgb = lab_to_rgb(lab)

    assert rgb.shape == (2, 3)
    assert np.allclose(rgb[0], [0, 0, 0], atol=1)
    assert np.allclose(rgb[1], [255, 255, 255], atol=1)

def test_rgb_to_lab_and_back():
    # Test random colors
    np.random.seed(42)
    rgb_orig = np.random.randint(0, 256, size=(100, 3), dtype=np.uint8)

    lab = rgb_to_lab(rgb_orig)
    rgb_restored = lab_to_rgb(lab)

    # We expect some rounding errors due to conversion
    assert np.allclose(rgb_orig, rgb_restored, atol=2)

def test_extract_palette_from_array():
    # Create a simple image array: mostly red, some blue
    img_array = np.zeros((100, 100, 3), dtype=np.uint8)
    img_array[:, :80] = [255, 0, 0]  # 80% red
    img_array[:, 80:] = [0, 0, 255]  # 20% blue

    palette = extract_palette(img_array, n_colors=2, max_iterations=10)

    assert len(palette) == 2
    # First color should be dominant (red)
    assert palette[0]["percentage"] > palette[1]["percentage"]
    assert palette[0]["rgb"][0] > 200 # Red dominant
    assert palette[1]["rgb"][2] > 200 # Blue dominant

def test_extract_palette_from_pil():
    # Create a simple PIL image
    img = Image.new('RGB', (100, 100))
    # Fill with green
    for x in range(100):
        for y in range(100):
            img.putpixel((x, y), (0, 255, 0))

    palette = extract_palette(img, n_colors=1)

    assert len(palette) == 1
    assert palette[0]["percentage"] == 100.0
    assert palette[0]["rgb"][1] > 200 # Green dominant
