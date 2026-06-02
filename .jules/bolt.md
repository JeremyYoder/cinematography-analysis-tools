## 2024-06-02 - Batched Tensor Inference
**Learning:** Sequential model inference loops (e.g., predict_image on each frame) dramatically underutilize GPU/CPU resources compared to stacking images into a single (N, C, H, W) batch tensor.
**Action:** Always refactor iterative single-frame inference calls into predict_images_batch where frames are buffered and passed as a single tensor to the model.
