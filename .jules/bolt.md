## 2024-05-18 - Avoid Repeated Hardware Polling in Inference Loops
**Learning:** PyTorch functions like `next(model.parameters()).device` and instantiating transform pipelines per-image in batched or loop inference cause massive CPU overhead and prevent efficient scaling.
**Action:** Always extract invariant operations out of processing loops. Pass `device` and `tfms` as optional arguments to leaf prediction functions so they can be reused across iterations or batch elements.
