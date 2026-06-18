import unittest
import torchvision.transforms as T
from cinematography_tools.transforms import get_inference_transforms, xtra_tfms, get_tfms

class TestTransforms(unittest.TestCase):
    def test_get_inference_transforms(self):
        tfms = get_inference_transforms(224)
        self.assertIsInstance(tfms, T.Compose)
        self.assertEqual(len(tfms.transforms), 4)

    def test_xtra_tfms(self):
        tfms = xtra_tfms()
        self.assertEqual(len(tfms), 3)
        self.assertIsInstance(tfms[0], T.RandomErasing)
        self.assertIsInstance(tfms[1], T.RandomPerspective)
        self.assertIsInstance(tfms[2], T.RandomAffine)

    def test_get_tfms(self):
        train_tfms, valid_tfms = get_tfms()
        self.assertIsInstance(train_tfms, T.Compose)
        self.assertIsInstance(valid_tfms, T.Compose)

if __name__ == '__main__':
    unittest.main()
