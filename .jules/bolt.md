## 2024-05-18 - Optimize extract_palette image downsampling
**Learning:** `extract_palette` creates full arrays for very large images and then subsamples, which uses excessive memory and takes longer (especially on multi-megapixel images). Using PIL's `thumbnail` method with `NEAREST` resampling before converting to a numpy array is faster and avoids large intermediate memory allocations without changing the color content.
**Action:** Apply `thumbnail` optimization with `NEAREST` resampling to limit image dimensions when processing large images for color extraction.
