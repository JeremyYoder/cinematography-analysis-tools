## 2024-06-20 - Optimize K-Means Color Extraction
**Learning:** Converting large high-resolution frames (e.g. 4k resolution) entirely into a NumPy array and random subsampling is extremely slow and memory-intensive, causing a performance bottleneck during color extraction.
**Action:** Utilize PIL's `.thumbnail()` method to resize the image to a much smaller bounding box (based on `sample_size`) before converting it to a NumPy array. This drastically reduces the memory footprint and CPU overhead required for subsampling.
