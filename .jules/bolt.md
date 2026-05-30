## 2024-05-30 - Batch Inference Optimization
**Learning:** In `predict_batch`, processing files in a `for` loop sequentially using `predict_image` is a bottleneck. We already have `predict_images_batch` which utilizes hardware much more effectively by stacking frames into a single `(N, 3, 224, 224)` tensor.
**Action:** Replace the sequential loop in `predict_batch` with chunked calls to `predict_images_batch` to massively improve throughput when analyzing a directory of images.
