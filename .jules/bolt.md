## 2023-10-27 - [Hoisting Invariant Operations]
**Learning:** Initializing transformations and extracting the model device in inference loops adds significant per-image overhead.
**Action:** Always hoist invariant operations (like device resolution and transform pipeline initialization) outside processing loops and pass them as parameters to prediction functions.
