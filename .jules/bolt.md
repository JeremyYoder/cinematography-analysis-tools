## 2024-05-19 - Initial bolt journal
**Learning:** Hoisting device and transform initialization in PyTorch loops drastically improves performance.
**Action:** Always check if we can pass device and tfms to prediction functions to avoid re-computation inside loops.
