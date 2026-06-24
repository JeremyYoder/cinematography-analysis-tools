## 2024-06-24 - PIL Downsampling Before NumPy Conversion
**Learning:** When downsampling large images for color-sensitive analysis (e.g., K-Means color clustering), converting the full PIL image to an un-downsampled NumPy array before random sampling causes excessive memory allocation and performance degradation.
**Action:** Resize PIL images using PIL's `.thumbnail(..., resample=Image.Resampling.NEAREST)` before NumPy conversion. This reduces memory allocation while preventing artificial color interpolation. Calculate target dimensions using the aspect ratio to yield the desired sample size.
