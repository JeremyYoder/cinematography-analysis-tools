import torchvision.transforms as T
from cinematography_tools.transforms import get_inference_transforms, xtra_tfms

def test_get_inference_transforms():
    tfms = get_inference_transforms(224)
    assert isinstance(tfms, T.Compose)
    # Check that it contains expected transforms
    transform_types = [type(t) for t in tfms.transforms]
    assert T.Resize in transform_types
    assert T.CenterCrop in transform_types
    assert T.ToTensor in transform_types
    assert T.Normalize in transform_types

def test_xtra_tfms():
    tfms = xtra_tfms()
    assert isinstance(tfms, list)
    assert len(tfms) == 3

    transform_types = [type(t) for t in tfms]
    assert T.RandomErasing in transform_types
    assert T.RandomPerspective in transform_types
    assert T.RandomAffine in transform_types
