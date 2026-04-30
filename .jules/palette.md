## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Custom Div Drop Zone Accessibility
**Learning:** Custom interactive elements like a `<div>` used for file drop zones are invisible to screen readers and keyboard users by default. Without adding specific ARIA roles (`role="button"`), tab indexing (`tabindex="0"`), and keyboard event handlers (for Enter/Space), users navigating via keyboard cannot trigger the file upload input.
**Action:** Always verify that custom interactive components replicate full semantic HTML element behaviors (focusability, semantic meaning, and keyboard interaction).
