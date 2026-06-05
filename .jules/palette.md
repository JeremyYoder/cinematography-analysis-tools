## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2026-06-05 - Div-based Button Accessibility
**Learning:** When using custom `div` elements as interactive drop zones/buttons (e.g., `.upload-card`), they inherently lack keyboard accessibility. You must manually provide `tabindex="0"`, a semantic `role="button"`, an `aria-label`, distinct `:focus-visible` styling, and a `keydown` event listener mapped to 'Enter' and 'Space' (with `e.preventDefault()` to stop page scrolling).
**Action:** Always implement this full suite of manual accessibility bindings when building custom interactive div elements.
