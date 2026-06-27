import unittest
import sys
from unittest.mock import MagicMock, patch

class TestTransforms(unittest.TestCase):
    @patch.dict(sys.modules, {'torchvision': MagicMock(), 'torchvision.transforms': MagicMock()})
    def test_get_inference_transforms(self):
        from cinematography_tools.transforms import get_inference_transforms
        tfms = get_inference_transforms()
        self.assertIsNotNone(tfms)

    @patch.dict(sys.modules, {'torchvision': MagicMock(), 'torchvision.transforms': MagicMock()})
    def test_xtra_tfms(self):
        from cinematography_tools.transforms import xtra_tfms
        tfms = xtra_tfms()
        self.assertIsInstance(tfms, list)

    @patch.dict(sys.modules, {'torchvision': MagicMock(), 'torchvision.transforms': MagicMock()})
    def test_get_tfms(self):
        from cinematography_tools.transforms import get_tfms
        train, val = get_tfms()
        self.assertIsNotNone(train)
        self.assertIsNotNone(val)

if __name__ == "__main__":
    unittest.main()
