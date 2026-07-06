## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-07-06 - Interactive Element Accessibility
**Learning:** Custom interactive elements (like the upload drop-zone div) used as buttons need proper ARIA roles (`role="button"`), keyboard focusability (`tabindex="0"`), accessible names (`aria-label`), visible focus states (`:focus-visible`), and keyboard event handlers (Enter/Space) to be fully accessible.
**Action:** Always ensure custom interactive divs/spans have `role`, `tabindex`, `aria-label` (if applicable), `:focus-visible` styles, and keyboard event handlers to function exactly like native `<button>` elements.
