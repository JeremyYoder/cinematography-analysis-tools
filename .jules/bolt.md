## 2024-05-18 - Hoisting Invariant Operations in Inference Loops
**Learning:** PyTorch invariant operations, such as resolving `next(model.parameters()).device` and initializing transform pipelines via `get_inference_transforms()`, cause significant overhead when executed repeatedly inside an inference loop.
**Action:** Always hoist these invariant operations outside of the processing loop (e.g., sequentially evaluating or batching image directories) to eliminate the overhead and improve throughput.
