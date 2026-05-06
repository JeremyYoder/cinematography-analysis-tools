## 2024-05-06 - [Performance Optimization] Hoisting variables out of loops

**Learning:** In `predict.py` there are several prediction functions (`predict_image`, `predict_images_batch`) that resolve the `device` (e.g. `device = next(model.parameters()).device`) and create transforms (`tfms = get_inference_transforms()`) inside the function, which get called repeatedly in a loop in functions like `predict_batch` and `cli.py` `cmd_analyze_video`. By making these optional arguments to `predict_image` and `predict_images_batch` and resolving them once before the loop in the caller, we can avoid redundant operations per frame.

**Action:** Update the prediction functions to accept optional `device` and `tfms` arguments, and update the callers (`predict_batch` in `predict.py` and `cmd_analyze_video` in `cli.py`) to hoist these calculations out of the loop and pass them into the prediction functions.
