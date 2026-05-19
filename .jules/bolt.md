## 2024-05-24 - Hoisting invariant operations to eliminate per-image overhead
**Learning:** PyTorch inference loops suffer from massive per-image overhead if invariant operations, such as resolving the device (`next(model.parameters()).device`) and initializing transform pipelines (`get_inference_transforms()`), are repeated for every image.
**Action:** Always hoist invariant operations outside processing loops and pass them as optional parameters to prediction functions to optimize batch processing.
