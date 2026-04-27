import unittest
import initialise
import torchvision.transforms as T

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_returns_list(self):
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)
        self.assertEqual(len(tfms), 3) # Because it returns 3 torchvision transforms
        self.assertIsInstance(tfms[0], T.RandomErasing)
        self.assertIsInstance(tfms[1], T.RandomPerspective)
        self.assertIsInstance(tfms[2], T.RandomAffine)

    def test_get_tfms(self):
        train_tfms, valid_tfms = initialise.get_tfms()
        self.assertIsInstance(train_tfms, T.Compose)
        self.assertIsInstance(valid_tfms, T.Compose)

    def test_get_model_data_exported(self):
        self.assertTrue(hasattr(initialise, 'get_model_data'))

if __name__ == '__main__':
    unittest.main()
