## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-29 - Interactive Div Accessibility
**Learning:** Custom interactive elements like the drag-and-drop div (`#drop-zone`) often lack native keyboard support. Users navigating via keyboard cannot trigger file selection if the element only responds to `click` events and lacks a `tabindex`.
**Action:** Always add `tabindex="0"`, semantic `role` attributes, `:focus-visible` styling, and `keydown` event listeners mapped to 'Enter' and 'Space' (with `e.preventDefault()`) when implementing div-based interactive components.
