## 2024-05-15 - PyTorch Inference Optimization
**Learning:** Sequential image processing loops in PyTorch inference are extremely slow.
**Action:** Replace sequential image processing loops with batched tensor operations (stacking inputs into an (N, C, H, W) tensor) to significantly improve inference performance.
