## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-15 - Custom Div Drop Zone Accessibility
**Learning:** When building custom drag-and-drop zones using purely `<div>` elements, they inherently lack keyboard focusability and interaction semantics, breaking accessibility for non-mouse users.
**Action:** Always add `role="button"`, `tabindex="0"`, a descriptive `aria-label`, visible `:focus-visible` CSS outlines, and a `keydown` event listener for 'Enter' and 'Space' keys to map keyboard interactions to the underlying hidden `<input type="file">`.
