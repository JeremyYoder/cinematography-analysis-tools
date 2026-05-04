## 2024-05-24 - PyTorch Device Resolution Overhead
**Learning:** Calling `next(model.parameters()).device` and `get_inference_transforms()` inside an inference loop causes massive per-image overhead, slowing down batch inference significantly.
**Action:** Always hoist invariant operations outside processing loops and pass them as optional parameters (`device=None, tfms=None`) evaluated independently.
