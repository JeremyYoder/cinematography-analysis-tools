## 2024-05-24 - K-Means Clustering Bottleneck in Color Extraction
**Learning:** K-Means color clustering on CIELAB pixels is a severe algorithmic bottleneck for performance. Processing 10,000 pixels is redundantly slow and doesn't substantially improve palette accuracy over a smaller sample.
**Action:** Reduce `sample_size` in `extract_palette` to 1000 to achieve a ~5x speedup in color extraction.
