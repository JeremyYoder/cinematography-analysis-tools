import pytest
import torch
import torch.nn as nn
from PIL import Image
from cinematography_tools.predict import predict_image, predict_images_batch

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3*224*224, 5)
    def forward(self, x):
        # Always output logits favoring the first class ('CS' according to SHOT_TYPES list)
        # SHOT_TYPES = ["CS", "ECS", "FS", "LS", "MS"]
        # Shape: (N, 5)
        logits = torch.zeros((x.size(0), 5))
        logits[:, 0] = 10.0
        logits = logits.to(x.device)
        return logits

def test_predict_image():
    model = DummyModel()
    model.eval()
    img = Image.new('RGB', (224, 224), color='black')

    res = predict_image(model, img)
    assert res['shot_type'] == 'CS'
    assert res['confidence'] > 99.0

def test_predict_images_batch():
    model = DummyModel()
    model.eval()
    img1 = Image.new('RGB', (224, 224), color='black')
    img2 = Image.new('RGB', (224, 224), color='white')

    res = predict_images_batch(model, [img1, img2])
    assert len(res) == 2
    assert res[0]['shot_type'] == 'CS'
    assert res[1]['shot_type'] == 'CS'
