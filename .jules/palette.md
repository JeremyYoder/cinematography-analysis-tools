## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-05-19 - Drop Zone Accessibility
**Learning:** Custom interactive `<div>` elements serving as drop zones or buttons require explicit accessibility enhancements because they do not have native keyboard support or semantic meaning like `<button>` elements do.
**Action:** Always add `role="button"`, `tabindex="0"`, `:focus-visible` outlines, and `keydown` event listeners for 'Enter' and 'Space' keys to ensure full keyboard navigation and screen reader support.
