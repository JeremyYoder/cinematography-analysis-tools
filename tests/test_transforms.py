import unittest
import torch
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.transforms import get_inference_transforms, get_tfms, xtra_tfms

class TestTransforms(unittest.TestCase):
    def test_get_inference_transforms(self):
        tfms = get_inference_transforms(size=224)

        # Create dummy PIL Image
        img = Image.new('RGB', (300, 300), color='red')

        tensor = tfms(img)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, (3, 224, 224))

    def test_xtra_tfms(self):
        tfms_list = xtra_tfms()
        self.assertTrue(len(tfms_list) > 0)

    def test_get_tfms(self):
        train_tfms, valid_tfms = get_tfms()
        self.assertIsNotNone(train_tfms)
        self.assertIsNotNone(valid_tfms)

if __name__ == '__main__':
    unittest.main()
