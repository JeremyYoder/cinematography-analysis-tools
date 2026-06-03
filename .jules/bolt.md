
## 2026-06-03 - Batched Tensor Operations in PyTorch
**Learning:** Sequential image processing loops in PyTorch (e.g. individually running inference) result in severe bottlenecks. Stacking inputs into an `(N, C, H, W)` tensor to utilize batched tensor operations yields significant performance improvements without architectural changes.
**Action:** When working on performance optimizations in PyTorch, always check if prediction loops can be rewritten to use batched operations instead of O(n) sequential calls.
