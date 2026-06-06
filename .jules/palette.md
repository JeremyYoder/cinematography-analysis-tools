## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2024-06-06 - Keyboard Accessibility for Div Components
**Learning:** When making custom div components act like interactive elements (e.g., drag-and-drop zones), they require explicit roles, `tabindex`, and `keydown` event listeners for 'Enter' and 'Space' to be fully keyboard accessible.
**Action:** Always add `tabindex="0"`, `role="button"`, and handle `keydown` events (remembering to use `e.preventDefault()` for Space) when creating custom interactive divs.
