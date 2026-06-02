## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2026-06-02 - Interactive Div Keyboard Accessibility
**Learning:** Custom div-based interactive components (like drag-and-drop zones) lack native keyboard support, completely blocking screen reader and keyboard-only users from interacting.
**Action:** When creating div-based buttons/zones, always ensure full keyboard accessibility by explicitly adding `tabindex="0"`, appropriate semantic `role="button"`, `aria-label`, `keydown` event listeners mapped to 'Enter' and 'Space' keys (with `e.preventDefault()` for Space), and distinct `:focus-visible` CSS styling.
