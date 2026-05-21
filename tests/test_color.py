import numpy as np
import pytest
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

def test_rgb_to_lab_and_back():
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    rgb_back = lab_to_rgb(lab)

    # Allow small precision errors due to uint8 rounding and float maths
    diff = np.abs(rgb.astype(int) - rgb_back.astype(int))
    assert np.all(diff <= 2), f"Differences too large: {diff}"

def test_extract_palette_numpy():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, :] = [255, 0, 0] # red
    image[:, 10:] = [0, 255, 0] # green

    palette = extract_palette(image, n_colors=2, sample_size=400) # no sub-sample
    assert len(palette) == 2

    hex_colors = [p['hex'] for p in palette]
    assert any(c.startswith('#ff') or c.startswith('#fe') or c.startswith('#fd') for c in hex_colors)
    assert any(c == '#00ff00' or c == '#00fe00' for c in hex_colors)

def test_extract_palette_pil():
    img = Image.new('RGB', (10, 10), color='blue')
    palette = extract_palette(img, n_colors=1)
    assert len(palette) == 1
    c = palette[0]['hex']
    assert c == '#0000ff' or c == '#0000fe'
