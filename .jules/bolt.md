## 2025-04-27 - Hoist invariant operations outside PyTorch inference loops
**Learning:** PyTorch inference loops inside `cinematography_tools.predict` were re-resolving the target device (`next(model.parameters()).device`) and initializing the preprocessing pipeline (`get_inference_transforms()`) sequentially for every frame during batch and directory execution.
**Action:** Always hoist invariant object initializations and hardware discovery outside of the `for` loops and pass them as optional arguments to inner functions.
