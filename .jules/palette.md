## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.

## 2025-04-10 - Custom Div Buttons
**Learning:** In browser-based AI edge applications, drag-and-drop file upload zones are often built using generic `div` elements, completely isolating keyboard and screen reader users from accessing the core functionality of the tool.
**Action:** When building or modifying custom interactive `div` containers (like upload drop zones), always implement `role="button"`, `tabindex="0"`, `keydown` event listeners for 'Enter' and 'Space' (with `e.preventDefault()` for Space to stop scrolling), and explicit `:focus-visible` styling to ensure comprehensive accessibility.
