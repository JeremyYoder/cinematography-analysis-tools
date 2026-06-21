## 2024-06-21 - Optimize Palette Extraction
**Learning:** Extracting palettes using K-Means is heavily bound by the number of pixels. Even when sampling later, generating the initial array (`np.array(img).reshape(-1, 3)`) is very slow for large images (e.g., HD/4K frames).
**Action:** Always resize the image using PIL's `.thumbnail()` method *before* converting it to a NumPy array to significantly reduce memory allocation and CPU time when subsampling large images for data analysis.
