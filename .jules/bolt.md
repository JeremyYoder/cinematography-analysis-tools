# Bolt's Journal
## 2024-05-18 - Hoist invariants out of prediction functions
**Learning:** Initializing transformations (`get_inference_transforms`) and resolving the device (`next(model.parameters()).device`) inside `predict_image` or `predict_images_batch` causes massive overhead when processing many images or video frames one by one.
**Action:** Extract these invariants outside the prediction functions or pass them as optional arguments.
