## 2024-04-28 - PyTorch Inference Loop Overhead
**Learning:** Initializing transformations (`get_inference_transforms()`) and resolving device placement (`next(model.parameters()).device`) inside per-frame inference loops introduces significant overhead in pure PyTorch data extraction pipelines, especially when running over many frames of video.
**Action:** Always hoist invariant operations like device resolution and transform initializations outside of the main processing loops to eliminate redundant calculations per iteration.
