## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2026-06-09 - Interactive Div Accessibility
**Learning:** When creating custom interactive elements like drag-and-drop zones using `<div>` tags, native semantic meaning and keyboard interaction are lost. Users relying on keyboards cannot reach or activate the element.
**Action:** Always add `tabindex="0"`, an appropriate `role="button"`, `aria-label`, and explicit `keydown` handlers for 'Enter' and 'Space' (with `e.preventDefault()`) along with `:focus-visible` CSS to fully restore native-like accessibility.
