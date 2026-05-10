## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-05-10 - Custom Interactive Elements Keyboard Accessibility
**Learning:** When turning standard HTML elements like `<div>` into interactive elements (e.g., a drag-and-drop file upload zone), they lack native keyboard accessibility. Users who navigate via keyboard cannot focus or activate them.
**Action:** Always add `role="button"`, `tabindex="0"`, a `keydown` event listener for 'Enter' and 'Space', and a visible `:focus-visible` outline in CSS for custom interactive elements.
