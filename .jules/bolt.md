## 2024-05-18 - K-Means Color Extraction Optimization
**Learning:** In CPU-bound environments when downsampling large images for color extraction (like K-Means), resizing PIL images with `Image.thumbnail` and `NEAREST` resampling before converting to a numpy array drastically reduces memory allocation and time compared to passing a large numpy array and randomly sampling from it, saving both conversion time and memory.
**Action:** Use `thumbnail` on PIL images before array conversion when random sampling is intended for large images.
