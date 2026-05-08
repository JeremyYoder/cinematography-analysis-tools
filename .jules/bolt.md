## 2024-05-24 - [Hoisting Device and Transform Initializations]
**Learning:** Initializing PyTorch transform pipelines (`torchvision.transforms.Compose`) and resolving the device dynamically (`next(model.parameters()).device`) inside a per-image prediction loop creates massive overhead, heavily degrading performance when analyzing videos frame-by-frame.
**Action:** Always hoist invariant operations (such as device resolution and transform definitions) outside prediction loops and pass them as optional arguments.
