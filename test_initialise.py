import unittest
import importlib

class TestInitialise(unittest.TestCase):
    def test_exports(self):
        """Test that the legacy initialise module exports the correct functions from cinematography_tools."""
        import initialise

        self.assertTrue(hasattr(initialise, 'get_tfms'))
        self.assertTrue(hasattr(initialise, 'xtra_tfms'))
        self.assertTrue(hasattr(initialise, 'get_model_data'))

        from cinematography_tools.transforms import get_tfms, xtra_tfms
        from cinematography_tools.model import load_model as get_model_data

        self.assertIs(initialise.get_tfms, get_tfms)
        self.assertIs(initialise.xtra_tfms, xtra_tfms)
        self.assertIs(initialise.get_model_data, get_model_data)

if __name__ == '__main__':
    unittest.main()
