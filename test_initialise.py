import sys
import unittest
import importlib.util
from unittest.mock import MagicMock, patch

class TestTransforms(unittest.TestCase):
    def test_xtra_tfms_default(self):
        from cinematography_tools.transforms import xtra_tfms
        tfms = xtra_tfms()
        # FastAI shim now returns 3 standard torchvision transforms
        self.assertEqual(len(tfms), 3)

    def test_get_tfms(self):
        from cinematography_tools.transforms import get_tfms
        import torchvision.transforms as T
        train_tfms, valid_tfms = get_tfms()

        self.assertIsInstance(train_tfms, T.Compose)
        self.assertIsInstance(valid_tfms, T.Compose)

if __name__ == '__main__':
    unittest.main()
