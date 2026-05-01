import unittest

# Import the actual module since it's just a proxy now
import initialise
import cinematography_tools.transforms
import cinematography_tools.model

class TestInitialise(unittest.TestCase):
    def test_exports(self):
        # Verify the __all__ list is correct
        expected_exports = ["get_tfms", "xtra_tfms", "get_model_data"]
        self.assertEqual(initialise.__all__, expected_exports)

        # Verify the actual functions point to the correct implementation
        self.assertIs(initialise.get_tfms, cinematography_tools.transforms.get_tfms)
        self.assertIs(initialise.xtra_tfms, cinematography_tools.transforms.xtra_tfms)
        self.assertIs(initialise.get_model_data, cinematography_tools.model.load_model)

    def test_xtra_tfms_default(self):
        # Now test the actual implementation of xtra_tfms
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)
        self.assertEqual(len(tfms), 3)

if __name__ == '__main__':
    unittest.main()
