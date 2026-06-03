## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2026-06-03 - Drag-and-Drop Keyboard Accessibility
**Learning:** The core interaction component (drag-and-drop zone) was implemented as a div, making it entirely inaccessible to keyboard users who cannot click or drag.
**Action:** When implementing custom interactive div components, always explicitly add tabindex, role, keydown event listeners mapped to Enter/Space, and :focus-visible styling.
