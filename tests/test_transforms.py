import unittest
import torchvision.transforms as T
from PIL import Image
from cinematography_tools.transforms import get_inference_transforms, xtra_tfms, get_tfms

class TestTransforms(unittest.TestCase):
    def test_get_inference_transforms(self):
        tfms = get_inference_transforms(224)
        self.assertIsInstance(tfms, T.Compose)
        img = Image.new('RGB', (256, 256))
        tensor = tfms(img)
        self.assertEqual(tensor.shape, (3, 224, 224))

    def test_xtra_tfms(self):
        tfms = xtra_tfms()
        self.assertIsInstance(tfms, list)
        self.assertEqual(len(tfms), 3)

    def test_get_tfms(self):
        train, valid = get_tfms()
        self.assertIsInstance(train, T.Compose)
        self.assertIsInstance(valid, T.Compose)

if __name__ == '__main__':
    unittest.main()
