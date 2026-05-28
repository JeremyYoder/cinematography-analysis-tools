## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-28 - Keyboard Accessibility for Custom Interactive Elements
**Learning:** Custom div-based interactive elements (like drag-and-drop zones used for file uploads) are inherently inaccessible to keyboard users because they cannot receive focus by default and do not respond to keyboard events.
**Action:** When implementing custom interactive UI elements, always ensure full keyboard accessibility by adding `tabindex="0"`, an appropriate semantic `role` (like "button"), a `keydown` event listener for 'Enter' and 'Space' keys, and distinct `:focus-visible` styling.
