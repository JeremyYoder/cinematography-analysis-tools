## 2025-06-18 - K-Means Color Subsampling Performance
**Learning:** In `extract_palette`, converting a 1080p image directly to a numpy array for subsampling is wildly slow (~2.0s to 2.7s), causing high memory allocation just to throw out 99% of pixels to reach the K-Means `sample_size`.
**Action:** Always resize large images using PIL (`img.thumbnail((150, 150), Image.Resampling.BILINEAR)`) *before* converting to a numpy array. This reduces color palette extraction time on high-res input by ~50x.
