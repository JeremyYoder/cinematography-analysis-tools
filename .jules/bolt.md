
## $(date +%Y-%m-%d) - [PyTorch Sequential Inference Bottleneck]
**Learning:** Hoisting device resolution or transform initialization outside of `predict_image` loops yields negligible real-world impact. The true performance bottleneck was calling `predict_image` sequentially in a loop, which fails to utilize the hardware effectively for multiple frames.
**Action:** Always replace sequential image processing loops with batched tensor operations (stacking inputs into an `(N, C, H, W)` tensor and calling the model once per batch) to significantly improve PyTorch inference performance.
