## 2025-02-20 - Optimize memory allocation in extract_palette via PIL thumbnail
**Learning:** Downsampling images directly via NumPy array conversion allocates unnecessary memory and CPU overhead for large images when only a small subset of pixels is needed.
**Action:** Use PIL's `.thumbnail()` method to resize the image to the required pixel count before converting to a NumPy array, which drastically improves performance in memory-bound operations.
