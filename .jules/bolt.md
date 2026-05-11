## 2024-05-18 - Hoist Invariant Operations in Inference Loops
**Learning:** PyTorch inference loops suffer massive per-image overhead if invariant operations like device resolution (`next(model.parameters()).device`) and transform pipeline initializations are executed for every image.
**Action:** Always hoist these invariant operations outside the processing loops and pass them as optional parameters to prediction functions to avoid re-computation.
