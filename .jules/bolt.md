## $(date +%Y-%m-%d) - Batched ML Inference
**Learning:** Sequential calls to ML inference models (like PyTorch ResNet) inside loops are highly inefficient because they fail to utilize the hardware's parallel tensor operations capability, leading to significant CPU/GPU underutilization.
**Action:** When performing repeated inference operations (e.g., video frame analysis), always accumulate inputs and utilize batched prediction functions to dramatically improve processing throughput.
