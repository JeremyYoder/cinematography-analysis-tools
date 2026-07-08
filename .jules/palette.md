## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Drag and Drop Keyboard Accessibility
**Learning:** Custom drag-and-drop zones (`<div class="upload-card">`) often break accessibility because they lack inherent keyboard focusability and interaction semantics. Screen readers and keyboard-only users cannot access them without deliberate modifications.
**Action:** When implementing custom upload zones, always add `role="button"`, `tabindex="0"`, a `:focus-visible` outline in CSS, and a `keydown` event listener for `Enter`/`Space` to ensure equivalent access for keyboard and assistive tech users.
