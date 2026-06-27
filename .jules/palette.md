## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2024-06-27 - Dynamic UI Accessibility
**Learning:** When dynamically updating UI containers with asynchronous results (e.g., AI predictions) without a page reload, screen readers will ignore the new content unless specifically instructed.
**Action:** Always apply `aria-live="polite"` to the result container so that screen readers announce the changes when they are rendered.
