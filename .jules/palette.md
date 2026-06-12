## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2025-05-18 - Keyboard Accessibility on Clickable Divs
**Learning:** When converting generic elements like `div`s into interactive buttons (e.g., `#drop-zone`), simply making them clickable with `addEventListener('click')` is insufficient. Screen reader users need explicit semantic roles (`role="button"`), while keyboard users require focusability (`tabindex="0"`) and explicit keydown handlers (e.g., `Enter` and `Space`) to trigger the action.
**Action:** Always pair `click` listeners on non-native interactive elements with equivalent `keydown` handlers and ensure they are focusable with distinct `:focus-visible` styles.
