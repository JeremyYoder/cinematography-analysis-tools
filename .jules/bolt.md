## 2024-06-25 - Hoisting invariant inference operations
**Learning:** PyTorch models have massive per-image overhead if `device` resolution (`next(model.parameters()).device`) and transform pipeline instantiations are placed *inside* the inference loop. In `cinematography-analysis-tools`, this overhead severely bottlenecks batch processing over large video directories.
**Action:** Always evaluate these invariants before the loop begins, and pass them down as optional parameters to atomic prediction functions like `predict_image`.
