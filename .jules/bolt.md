## 2025-02-12 - Batch Predict Optimization
**Learning:** Sequential inference using `predict_image` inside `predict_batch` repeatedly creates small single-item tensors, moving them to GPU, severely underutilizing parallel processing power. Also `predict_image` creates transforms over and over on each iteration.
**Action:** Always batch I/O and preprocessing in a loop and send `batch_size` items to inference simultaneously. `predict_images_batch` transforms a $O(N)$ operation to $O(N/B)$ reducing processing time significantly.
