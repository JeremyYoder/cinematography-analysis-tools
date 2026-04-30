import sys
import unittest

import initialise

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = initialise.xtra_tfms()
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_returns_list(self):
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)

    def test_exports(self):
        from cinematography_tools.transforms import get_tfms, xtra_tfms
        from cinematography_tools.model import load_model as get_model_data
        self.assertIs(initialise.get_tfms, get_tfms)
        self.assertIs(initialise.xtra_tfms, xtra_tfms)
        self.assertIs(initialise.get_model_data, get_model_data)

if __name__ == '__main__':
    unittest.main()
