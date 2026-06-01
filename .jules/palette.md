## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2026-06-01 - Div Accessibility
**Learning:** Custom div-based interactive elements require manual implementation of keyboard navigation, ARIA roles, and focus states.
**Action:** When creating div-based buttons or dropzones, always include tabindex, ARIA roles, keydown listeners (Enter/Space), and :focus-visible styles.
