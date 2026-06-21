## 2025-04-10 - CLI Developer Experience
**Learning:** For command-line tools processing multiple files (like `get-preds.py`), printing a raw dump of files (e.g. `print(files)`) creates poor Developer Experience and pollutes the console, especially with large datasets. Additionally, lacking progress indicators during long synchronous operations makes the process opaque.
**Action:** Replace raw file list dumps with summary counts (`Found X images`), ensure empty states are handled gracefully with early returns, and use simple `enumerate` loops to print clear progress indicators (`Processing idx/total`).

## 2024-06-21 - Interactive Custom Elements
**Learning:** In a vanilla HTML/JS setup without a framework, adding simple `div`-based custom interactive elements (like a drop zone) requires explicit keyboard handler mapping. Specifically, listening for the 'Space' key on custom div buttons triggers default page scrolling if `e.preventDefault()` is not called inside the keydown listener.
**Action:** Always include `if (e.key === ' ') e.preventDefault();` when capturing the Space key for custom interactive elements.
