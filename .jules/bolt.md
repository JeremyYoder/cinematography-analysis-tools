## 2024-05-14 - Initialize Bolt's Journal
**Learning:** Initiated journal to track Bolt learnings
**Action:** Append future critical insights here.
## 2024-05-14 - Hoist Invariant Operations in Inference Loops
**Learning:** In PyTorch inference loops, fetching the model's device (`next(model.parameters()).device`) and initializing transform pipelines per image creates massive overhead.
**Action:** Always hoist invariant operations outside the processing loop and pass them as optional parameters to prediction functions.
