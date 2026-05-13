import numpy as np
from cinematography_tools.color import rgb_to_lab

def test_rgb_to_lab():
    # Test with black (0, 0, 0)
    rgb = np.array([[0, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [0, 0, 0], atol=1e-2)

    # Test with white (255, 255, 255)
    rgb = np.array([[255, 255, 255]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [100, 0, 0], atol=1e-1)

    # Test with pure red (255, 0, 0) - known standard CIELAB values for sRGB red
    rgb = np.array([[255, 0, 0]], dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    assert np.allclose(lab[0], [53.24, 80.09, 67.20], atol=1e-1)
