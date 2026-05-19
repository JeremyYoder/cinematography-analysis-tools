## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Custom Interactive Elements Accessibility
**Learning:** Custom interactive elements, like a `div` styled as a drop zone or button, are completely invisible to screen readers and inaccessible via keyboard navigation by default, frustrating users who rely on non-pointer inputs.
**Action:** When building custom interactive elements, always ensure they are accessible by adding `role="button"`, `tabindex="0"`, `:focus-visible` styles, and keyboard event listeners for 'Enter' and 'Space' to mimic native `<button>` behavior.
