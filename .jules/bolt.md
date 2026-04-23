
## 2024-05-18 - Hoisting Invariant Operations in PyTorch Inference Loops
**Learning:** PyTorch inference loops can suffer significant overhead when operations like device resolution (`next(model.parameters()).device`) and transform pipeline initializations (`get_inference_transforms()`) are evaluated redundantly for every image.
**Action:** Always hoist these invariant operations outside the processing loop in functions like `predict_batch` and pass them as optional arguments down to single-item functions like `predict_image`. This reduces per-item overhead significantly without changing behavior.
