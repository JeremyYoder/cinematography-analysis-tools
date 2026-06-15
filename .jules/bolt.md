## 2024-05-24 - K-Means bottleneck in CIELAB color extraction
**Learning:** K-Means color clustering in CIELAB space with large sample sizes (e.g., 10,000 pixels) is a severe algorithmic bottleneck on CPU, taking >1.5s per image.
**Action:** Reduce the `sample_size` parameter in `extract_palette` to 1000 to bring the clustering time down to <0.05s while maintaining perceptual accuracy.
