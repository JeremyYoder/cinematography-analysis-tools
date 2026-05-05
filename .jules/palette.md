## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).
## 2025-05-18 - Keyboard Accessibility of Custom Drop Zones
**Learning:** Custom interactive elements like a `div` used as a file drop zone completely lock out keyboard users when the native `<input type="file">` inside is hidden (e.g., `display: none;`). Screen readers and Tab navigation will bypass the element entirely.
**Action:** Always ensure custom drop zones and buttons use `role="button"`, `tabindex="0"`, `:focus-visible` CSS outlines, and `keydown` event listeners for 'Enter' and 'Space' to trigger the underlying hidden input.
