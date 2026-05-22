import numpy as np
import pytest
from PIL import Image
from pathlib import Path
from unittest.mock import patch, MagicMock

from cinematography_tools.color import (
    rgb_to_lab,
    lab_to_rgb,
    extract_palette,
    extract_palettes_batch
)

def test_rgb_to_lab_black_and_white():
    # Test black and white
    rgb = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)

    # Black should be L=0, a=0, b=0
    assert np.allclose(lab[0], [0, 0, 0], atol=1.0)

    # White should be L=100, a=0, b=0 (approx)
    assert np.allclose(lab[1], [100, 0, 0], atol=1.0)

def test_rgb_to_lab_red():
    # Test pure red
    rgb = np.array([[255, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)

    # Red in CIELAB is approx L=53, a=80, b=67
    assert np.allclose(lab[0], [53.24, 80.09, 67.20], atol=1.0)

def test_lab_to_rgb_black_and_white():
    # Test black and white
    lab = np.array([[0, 0, 0], [100, 0, 0]], dtype=np.float64)
    rgb = lab_to_rgb(lab)

    # Black should be [0, 0, 0]
    assert np.allclose(rgb[0], [0, 0, 0], atol=1)

    # White should be [255, 255, 255]
    assert np.allclose(rgb[1], [255, 255, 255], atol=1)

def test_lab_to_rgb_red():
    # Test pure red CIELAB
    lab = np.array([[53.24, 80.09, 67.20]], dtype=np.float64)
    rgb = lab_to_rgb(lab)

    # Should convert back to ~[255, 0, 0]
    assert np.allclose(rgb[0], [255, 0, 0], atol=1)

def test_extract_palette_synthetic_image():
    # Create a synthetic image with two dominant colors (Red and Blue)
    red_block = np.zeros((10, 10, 3), dtype=np.uint8)
    red_block[:] = [255, 0, 0]

    blue_block = np.zeros((5, 10, 3), dtype=np.uint8)
    blue_block[:] = [0, 0, 255]

    img_array = np.vstack([red_block, blue_block])
    img = Image.fromarray(img_array)

    # Extract 2 colors
    palette = extract_palette(img, n_colors=2, sample_size=150)

    assert len(palette) == 2

    # The first color should be red since it takes up 2/3 of the image
    assert palette[0]['rgb'] in [(255, 0, 0), (254, 0, 0)]
    assert palette[0]['hex'] in ['#ff0000', '#fe0000']
    assert palette[0]['percentage'] > 50.0

    # The second color should be blue
    assert palette[1]['rgb'] in [(0, 0, 255), (0, 0, 254)]
    assert palette[1]['hex'] in ['#0000ff', '#0000fe']

def test_extract_palette_numpy_input():
    # Ensure it works directly with numpy array input
    img_array = np.zeros((10, 10, 3), dtype=np.uint8)
    img_array[:] = [0, 255, 0]

    palette = extract_palette(img_array, n_colors=1)

    assert len(palette) == 1
    assert palette[0]['rgb'] in [(0, 255, 0), (0, 254, 0)]

@patch('cinematography_tools.color.extract_palette')
def test_extract_palettes_batch(mock_extract_palette, tmp_path):
    mock_extract_palette.return_value = [
        {'rgb': (255, 0, 0), 'hex': '#ff0000'}
    ]

    file1 = tmp_path / "img1.jpg"
    file2 = tmp_path / "img2.png"

    paths = [file1, file2]

    results = extract_palettes_batch(paths, n_colors=1)

    assert len(results) == 2
    assert results[0]['file'] == "img1.jpg"
    assert results[0]['palette'] == [{'rgb': (255, 0, 0), 'hex': '#ff0000'}]
    assert results[1]['file'] == "img2.png"
    assert results[1]['palette'] == [{'rgb': (255, 0, 0), 'hex': '#ff0000'}]

    assert mock_extract_palette.call_count == 2

@patch('cinematography_tools.color.extract_palette')
def test_extract_palettes_batch_error_handling(mock_extract_palette, tmp_path):
    # Make extract_palette raise an exception
    mock_extract_palette.side_effect = Exception("Failed to open image")

    file1 = tmp_path / "bad_img.jpg"
    paths = [file1]

    results = extract_palettes_batch(paths, n_colors=1)

    assert len(results) == 1
    assert results[0]['file'] == "bad_img.jpg"
    assert results[0]['palette'] == []
    assert "Failed to open image" in results[0]['error']
