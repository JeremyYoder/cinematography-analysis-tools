## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-05-18 - Keyboard accessibility for div-based Drop Zones
**Learning:** Custom interactive UI elements, particularly `<div>`-based drop zones, lack native keyboard accessibility. Merely relying on drag-and-drop and mouse clicks excludes keyboard-only and screen reader users from accessing core functionality.
**Action:** When implementing custom interactive elements like drop zones, always ensure full keyboard accessibility by explicitly adding `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for 'Enter' and 'Space' keys.
