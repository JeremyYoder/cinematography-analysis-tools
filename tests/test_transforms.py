import unittest
import torchvision.transforms as T
from cinematography_tools.transforms import get_inference_transforms, xtra_tfms, get_tfms

class TestTransforms(unittest.TestCase):
    def test_get_inference_transforms(self):
        tfms = get_inference_transforms(size=224)
        self.assertIsInstance(tfms, T.Compose)

        # Verify the specific transforms are in the Compose object
        transform_types = [type(t) for t in tfms.transforms]
        self.assertIn(T.Resize, transform_types)
        self.assertIn(T.CenterCrop, transform_types)
        self.assertIn(T.ToTensor, transform_types)
        self.assertIn(T.Normalize, transform_types)

    def test_xtra_tfms(self):
        tfms = xtra_tfms(base_size=400)
        self.assertIsInstance(tfms, list)
        self.assertEqual(len(tfms), 3)

        transform_types = [type(t) for t in tfms]
        self.assertIn(T.RandomErasing, transform_types)
        self.assertIn(T.RandomPerspective, transform_types)
        self.assertIn(T.RandomAffine, transform_types)

    def test_get_tfms(self):
        train_tfms, valid_tfms = get_tfms()
        self.assertIsInstance(train_tfms, T.Compose)
        self.assertIsInstance(valid_tfms, T.Compose)

        train_types = [type(t) for t in train_tfms.transforms]
        self.assertIn(T.ColorJitter, train_types)
        self.assertIn(T.RandomHorizontalFlip, train_types)
        self.assertIn(T.Normalize, train_types)
