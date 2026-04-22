## 2024-05-24 - Hoisting Invariant PyTorch Operations

**Learning:** When predicting images in a loop (e.g. `predict_batch` or streaming frames in `cmd_analyze_video`), invariant operations such as resolving the device (`next(model.parameters()).device`) and initializing transform pipelines (`get_inference_transforms()`) cause measurable overhead if called per frame.
**Action:** Always refactor sequential PyTorch inference loops to hoist these invariant operations outside the processing loop and pass them into prediction helpers.
