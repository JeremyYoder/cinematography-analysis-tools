## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2026-05-23 - Accessible Drag and Drop Zones
**Learning:** Custom interactive elements like `<div>`-based drag-and-drop zones require explicit keyboard accessibility. Users navigating via keyboard cannot activate them without `role="button"`, `tabindex="0"`, `keydown` event listeners for Enter/Space, and visible focus states.
**Action:** When implementing custom interactive UI elements, always ensure they are fully accessible to screen readers and keyboard users.
