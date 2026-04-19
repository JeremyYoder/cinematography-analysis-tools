## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-19 - Accessible Drop Zones
**Learning:** Custom interactive elements, like a `div` acting as a drop zone for file uploads, are invisible to keyboard users without explicit attributes. They lack focusability, semantic meaning to screen readers, and do not trigger default click behaviors via keyboard events.
**Action:** When implementing custom interactive elements like drop zones, always add `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and a `keydown` event listener for 'Enter' and 'Space' to ensure full keyboard and screen reader accessibility.
