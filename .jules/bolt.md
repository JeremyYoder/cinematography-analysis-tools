## 2025-02-18 - Avoid PyTorch Invariants in Hot Inference Loops
**Learning:** Initializing PyTorch transforms (like `T.Compose`) and resolving model devices via `next(model.parameters()).device` inside prediction loops or API endpoints adds significant per-image overhead and drastically reduces throughput, especially for video frame analysis.
**Action:** Always hoist these invariant operations out of loops/request scope and pass them as optional parameters to inference functions to maximize hardware utilization.
