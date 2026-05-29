## 2024-05-29 - Hoisting Invariant Operations in PyTorch Inference Loops
**Learning:** In PyTorch inference loops, operations like resolving the device (`next(model.parameters()).device`) and initializing transform pipelines (`get_inference_transforms()`) introduce massive per-image overhead if done inside functions like `predict_image` that are called repeatedly in a loop.
**Action:** Always hoist invariant operations outside processing loops and pass them as optional parameters to prediction functions to eliminate per-image overhead.
