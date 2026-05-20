## 2024-05-24 - Hoist Invariant Operations in Inference Loops
**Learning:** PyTorch inference loops suffer from massive overhead when resolving the model's device (`next(model.parameters()).device`) and initializing transform pipelines per image.
**Action:** Always hoist invariant operations outside the processing loops and pass them as optional parameters to prediction functions.
