## 2025-02-27 - Optimize image processing before NumPy array conversion
**Learning:** When downsampling large images for color-sensitive analysis (e.g., K-Means color clustering), converting large PIL images directly to a NumPy array creates massive memory and processing overhead.
**Action:** Resize PIL images using PIL's `.thumbnail(..., resample=Image.Resampling.NEAREST)` before NumPy conversion. This reduces memory allocation while preventing artificial color interpolation. Calculate dimensions using the aspect ratio to maintain image proportions.
