## 2024-05-24 - K-Means Clustering Bottleneck
**Learning:** K-Means clustering for CIELAB color extraction in `extract_palette` is a severe CPU bottleneck in this codebase. Using a default `sample_size` of 10,000 pixels is overly conservative and causes ~1.5s latency per image without meaningful improvements in perceptual color accuracy compared to smaller sample sizes.
**Action:** When performing algorithmic clustering on images, aggressively sub-sample pixels (e.g., 2500 pixels) to achieve significant speedups while maintaining visual accuracy.
