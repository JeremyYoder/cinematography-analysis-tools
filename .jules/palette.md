## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-04-10 - Accessible Custom Drop Zones
**Learning:** Using a custom `div` for file drop zones breaks native keyboard accessibility and screen reader support unless explicitly built-in. AI prediction results that dynamically appear without page reloads are completely invisible to screen readers unless marked with `aria-live`.
**Action:** Always add `role="button"`, `tabindex="0"`, `keydown` event listeners (Enter/Space), and `:focus-visible` styles to custom interaction zones. Add `aria-live="polite"` to dynamic AI result containers.
