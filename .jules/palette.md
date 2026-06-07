## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2026-06-07 - Div-based Interactive Elements Keyboard Accessibility
**Learning:** When implementing custom interactive elements (like div-based drag-and-drop upload zones) as the 'Palette' UX agent, they are not accessible to keyboard users by default. You must explicitly add `tabindex="0"`, semantic roles, `:focus-visible` styles, and explicit `keydown` listeners for 'Enter' and 'Space'.
**Action:** Always include `e.preventDefault()` when mapping the 'Space' key to an action on custom elements to prevent the browser's default behavior of scrolling the page downwards.
