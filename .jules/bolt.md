## 2026-04-29 - Hoist Invariant PyTorch Operations
**Learning:** PyTorch invariant operations, such as resolving the device via `next(model.parameters()).device` or initializing transform pipelines via `get_inference_transforms()`, introduce unnecessary overhead when re-evaluated repeatedly within large inference or frame-extraction loops.
**Action:** Always hoist these invariant operations outside the inference loop. Initialize them once beforehand and pass them down into the local inference context to improve inference performance and reduce latency.
