## 2024-05-19 - Hoist invariant operations outside of inference loops
**Learning:** PyTorch inference loops (e.g. over directories or batches) suffer massive per-image overhead if invariant operations like device resolution (`next(model.parameters()).device`) and transform pipeline initializations (`get_inference_transforms()`) are inside the prediction functions.
**Action:** Always add them as optional arguments and hoist their evaluation outside the main processing loop to evaluate once per batch.
