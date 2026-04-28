import sys
import unittest
from unittest.mock import MagicMock, patch

import initialise
import torchvision.transforms as T

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = initialise.xtra_tfms()
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_base_size(self):
        base_size = 400
        tfms = initialise.xtra_tfms(base_size=base_size)
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_returns_list(self):
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)
        for tfm in tfms:
            # They should be instances of torchvision transforms
            self.assertTrue(
                isinstance(tfm, T.RandomErasing) or
                isinstance(tfm, T.RandomPerspective) or
                isinstance(tfm, T.RandomAffine)
            )

if __name__ == '__main__':
    unittest.main()
