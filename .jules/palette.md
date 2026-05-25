## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Custom Interactive Elements Accessibility
**Learning:** Custom interactive elements, such as `<div>`-based drop zones, inherently lack basic keyboard accessibility (tab navigation and Enter/Space activation) which breaks functionality for non-mouse users and screen readers.
**Action:** Always add `role="button"`, `tabindex="0"`, `:focus-visible` styling, and `keydown` event listeners handling 'Enter' and 'Space' to any custom interactive component. Use `aria-hidden="true"` to explicitly hide purely decorative internal elements from screen readers.
