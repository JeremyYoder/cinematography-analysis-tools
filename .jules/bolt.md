## 2025-02-28 - Hoisting Invariant PyTorch Operations
**Learning:** Initializing transformations (`get_inference_transforms`) and resolving device bindings (`next(model.parameters()).device`) directly inside loop-invoked functions (`predict_image`) introduces significant overhead per frame.
**Action:** Always hoist these invariant operations outside of inference loops (e.g., in batch processing or streaming pipelines) and pass them as optional arguments to avoid redundant initialization.
