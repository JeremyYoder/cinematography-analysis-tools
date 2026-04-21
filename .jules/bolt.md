## 2026-04-21 - Hoisting invariant operations
**Learning:** In PyTorch inference loops, operations like device resolution and transform pipeline instantiation add significant overhead.
**Action:** Always hoist invariant operations outside the processing loop.
