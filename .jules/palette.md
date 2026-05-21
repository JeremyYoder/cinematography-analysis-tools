## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-21 - Custom Div-based Interactive Elements
**Learning:** Creating custom interactive elements like drop zones using `div` tags instead of semantic HTML requires explicit accessibility enhancements. Without them, keyboard users and screen readers cannot interact with the element.
**Action:** When building interactive `div` elements, always add `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for 'Enter' and 'Space' keys. Additionally, use `aria-hidden="true"` to explicitly hide purely decorative internal elements.
