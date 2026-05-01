## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-05-01 - Keyboard Accessibility for Custom Drop Zones
**Learning:** Custom interactive elements like `<div>`-based drop zones or upload cards are inaccessible to keyboard users by default, preventing them from uploading files without a mouse.
**Action:** Always ensure full keyboard accessibility for custom interactive elements by adding `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for 'Enter' and 'Space' keys. Additionally, hide decorative icons from screen readers using `aria-hidden="true"`.
