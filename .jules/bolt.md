## 2024-05-20 - [Avoid repeated `.get()` calls inside tight inference loops]
**Learning:** Repeatedly calling dictionary `.get()` inside a `max()` key function to break ties during inference prediction aggregation creates unnecessary overhead, especially for larger arrays.
**Action:** Pre-calculate categorical fallbacks or hierarchy mappings into arrays and use index-based comparisons inside hot paths (`predict_images_batch`).
