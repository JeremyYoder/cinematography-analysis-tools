## 2024-06-19 - Optimize K-Means color clustering memory allocation
**Learning:** When downsampling or subsampling large images for data analysis (e.g., K-Means color clustering), converting the full-resolution image to a NumPy array first causes massive memory allocation and CPU overhead.
**Action:** Always resize the image using PIL's `.thumbnail()` method *before* converting it to a NumPy array to significantly reduce memory allocation and CPU time.
