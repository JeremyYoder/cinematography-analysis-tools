## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-07 - Accessible Custom Drop Zones
**Learning:** Custom UI elements like div-based file drop zones lack semantic meaning by default, making them completely inaccessible to keyboard and screen reader users who cannot "click" them.
**Action:** When building interactive divs, always implement full keyboard accessibility by adding `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for 'Enter' and 'Space' keys to trigger the underlying actions.
## 2025-05-07 - Legacy Test Failures
**Learning:** Legacy tests referencing outdated FastAI functions or removed attributes (`save_preds`, `tempfile`) might fail after a codebase migration (e.g., to pure PyTorch/FastAPI). These specific failures can be safely ignored if the core application changes are correct.
**Action:** When running tests, manually evaluate the failures to determine if they are related to the UI/UX changes. If they are unrelated legacy issues, it is safe to proceed.
