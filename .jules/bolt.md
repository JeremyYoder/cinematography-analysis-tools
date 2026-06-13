## 2024-05-24 - Batching PyTorch Inference
**Learning:** Sequential image processing loops in PyTorch inference yield poor performance because they underutilize hardware. Micro-optimizations like hoisting device resolution yield negligible real-world impact compared to batched tensor operations.
**Action:** Always replace sequential image processing loops with batched tensor operations (stacking inputs into an `(N, C, H, W)` tensor) to significantly improve PyTorch inference performance.
