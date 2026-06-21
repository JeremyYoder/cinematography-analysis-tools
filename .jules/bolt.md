## 2024-06-21 - Optimize image loading for K-means color clustering
**Learning:** When downsampling or subsampling large images for data analysis (e.g., K-Means color clustering in `extract_palette`), loading the entire image into a NumPy array and then randomly sampling pixels is extremely slow and memory-intensive due to the large array allocation.
**Action:** Always resize the image using PIL's `.thumbnail()` method (which maintains aspect ratio) *before* converting it to a NumPy array. This significantly reduces memory allocation and CPU time prior to the K-means clustering.
