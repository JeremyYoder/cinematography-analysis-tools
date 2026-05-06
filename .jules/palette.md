## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-05-18 - Keyboard Accessibility for Custom Drop Zones
**Learning:** Custom interactive elements, like a file drop zone built with a `div`, require explicit keyboard support (e.g. `role="button"`, `tabindex="0"`, `:focus-visible` styles, and keydown listeners for Enter/Space) to be fully accessible, whereas native `<button>` or `<input>` elements provide this automatically.
**Action:** When implementing custom interactive elements, always ensure they are fully keyboard navigable and provide clear visual focus indicators.
