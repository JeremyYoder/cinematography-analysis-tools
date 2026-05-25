## 2026-05-25 - PyTorch Invariant Operation Overhead
**Learning:** PyTorch invariant operations (like resolving devices via `next(model.parameters()).device` and instantiating transform pipelines) cause massive per-image overhead if left inside processing loops.
**Action:** Always hoist these operations outside of prediction loops, pre-calculate them once, and pass them as optional arguments down to prediction functions.
