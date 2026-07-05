## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2026-07-05 - Missing Keyboard Accessibility on File Upload Dropzones
**Learning:** Custom file upload dropzones implemented with `div` elements often lack native keyboard focus and activation semantics, making them inaccessible to keyboard-only users who cannot "click" to browse.
**Action:** Always add `role="button"`, `tabindex="0"`, and an `aria-label` to custom dropzones. Additionally, attach a `keydown` event listener for 'Enter' and 'Space' keys to trigger the hidden file input, and ensure visual focus states (`:focus-visible`) are clearly defined in CSS.
