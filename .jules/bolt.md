## 2024-05-24 - PIL Thumbnail for Fast Image Downsampling
**Learning:** Converting large PIL Images to full-resolution NumPy arrays before sampling pixels is a severe performance and memory bottleneck.
**Action:** Always downsample images using PIL's `.thumbnail(..., resample=Image.Resampling.NEAREST)` prior to NumPy conversion when extracting colors or subsampling pixels.
