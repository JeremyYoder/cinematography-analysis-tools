## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-18 - Interactive Div Accessibility
**Learning:** `<div>`-based drop zones or custom buttons are inaccessible to keyboard and screen-reader users by default. They lack native focus management and keyboard event handling.
**Action:** When implementing custom interactive elements like drop zones, always add `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for the 'Enter' and 'Space' keys to ensure full accessibility. Also use `aria-hidden="true"` to explicitly hide purely decorative internal elements.
