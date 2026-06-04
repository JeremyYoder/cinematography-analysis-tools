## 2026-06-04 - PyTorch Inference Bottlenecks
**Learning:** Sequential PyTorch inference loops (processing one image at a time) severely underutilize hardware, especially GPUs. Stacking inputs into (N, C, H, W) tensors for batched operations is essential.
**Action:** Replace sequential 'predict_image' loops with batched tensor processing ('predict_images_batch') when analyzing directories or video streams.
