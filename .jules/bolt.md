## 2024-05-24 - Optimizing PyTorch Inference Loops
**Learning:** Sequential image processing loops with PyTorch are slow due to overhead and under-utilizing the hardware.
**Action:** Replace sequential `predict_image` loops with batched tensor operations (stacking inputs into an `(N, C, H, W)` tensor) using functions like `predict_images_batch` to significantly improve inference performance for both directories of images and streaming video.
