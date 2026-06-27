# Bolt's Performance Journal

## 2024-05-18 - K-Means Color Clustering Bottleneck in extract_palette
**Learning:** Extracting CIELAB color palettes natively with `scikit-learn`'s KMeans clustering is heavily bound by array construction overhead for large imagery. PIL Images were being cast directly to massive Nx3 numpy arrays (`pixels = np.array(image.convert("RGB")).reshape(-1, 3)`) *before* random sub-sampling occurred, leading to severe memory pressure and latency.
**Action:** Always resize PIL images using `Image.thumbnail(..., resample=Image.Resampling.NEAREST)` *prior* to NumPy array conversion. Since we only want to pick out random pixel colors anyway, `thumbnail` natively drops extraneous pixels significantly faster than instantiating the full array.
