## 2024-05-18 - Hoisting Invariant Operations out of PyTorch Inference Loops
**Learning:** Initializing PyTorch transform pipelines (e.g., `get_inference_transforms()`) and resolving device locations (e.g., `next(model.parameters()).device`) per-frame inside an inference loop causes substantial CPU overhead. This is especially impactful for batched sequential video processing.
**Action:** Always hoist these invariant operations outside of the processing loops and inject them as arguments into the core processing functions to eliminate redundant parameter accesses and initializations.
