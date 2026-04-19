import unittest
from unittest.mock import patch
import torchvision.transforms as T

import initialise

class TestInitialise(unittest.TestCase):
    def test_exports(self):
        self.assertTrue(hasattr(initialise, 'get_tfms'))
        self.assertTrue(hasattr(initialise, 'xtra_tfms'))
        self.assertTrue(hasattr(initialise, 'get_model_data'))

    def test_xtra_tfms(self):
        tfms = initialise.xtra_tfms()
        self.assertEqual(len(tfms), 3)
        self.assertIsInstance(tfms[0], T.RandomErasing)
        self.assertIsInstance(tfms[1], T.RandomPerspective)
        self.assertIsInstance(tfms[2], T.RandomAffine)

if __name__ == '__main__':
    unittest.main()
