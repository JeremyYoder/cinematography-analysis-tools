## 2024-06-06 - Batched PyTorch inference
**Learning:** Sequential image processing loops in PyTorch create massive setup overhead and bottleneck inference speeds. Batched prediction logic was available (`predict_images_batch`) but not utilized for the core directory classification pipeline.
**Action:** Replaced sequential loop in `predict_batch` with `predict_images_batch` stacking inputs into a single `(N, 3, 224, 224)` tensor. Reduced prediction time significantly (from ~2.7s to ~1.7s on 20 test images).
