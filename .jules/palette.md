
## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Custom Interactive Element Accessibility
**Learning:** Custom interactive elements like `div` drop zones must have `role="button"`, `tabindex="0"`, `keydown` event listeners (for 'Enter' and 'Space'), and clear `:focus-visible` styling to be fully accessible. Dynamic UI containers that update with async results need `aria-live="polite"` so screen readers announce changes.
**Action:** Always verify keyboard accessibility (`tabindex`, `keydown`, focus styles) and screen reader announcements (`aria-live`) for custom interactive widgets and dynamic content containers.
