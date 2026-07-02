## 2025-03-09 - PIL Thumbnail Resampling for Large Image Color Extraction
**Learning:** When downsampling large images for color-sensitive analysis (e.g., K-Means color clustering), resizing PIL images using PIL's `.thumbnail(..., resample=Image.Resampling.NEAREST)` before NumPy conversion significantly reduces memory allocation and execution time, while preventing artificial color interpolation.
**Action:** Always resize PIL images to their sample target dimensions before converting them to raw numpy arrays.
