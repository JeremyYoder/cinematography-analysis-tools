## 2024-05-24 - Arbitrary file deletion via hardcoded temporary directories
**Vulnerability:** `get-heatmaps.py` hardcoded a temporary directory path (`path_img/'train'`) and subsequently deleted it via `shutil.rmtree` at the end of the script. This created an arbitrary file deletion vulnerability if the user already had a directory named `train` within the provided image path, which would be destroyed without warning. Furthermore, the cleanup code was not wrapped in a `finally` block, meaning any exception during heatmap generation would leave files trapped inside the dummy directory.
**Learning:** Hardcoding temporary directory names in user-provided paths is dangerous, especially when combined with recursive deletion tools like `rmtree`. This pattern assumes full ownership of the filesystem namespace and neglects the possibility of collisions with user data.
**Prevention:** Always use dynamic temporary directory provisioning (e.g., `tempfile.mkdtemp`) to guarantee unique paths and prevent namespace collisions. Additionally, always wrap operations that modify user state or files in `try...finally` blocks to ensure deterministic cleanup and safe restoration of user state, even in the event of errors or exceptions.

## 2024-05-25 - FastAPI DoS and Information Disclosure Vulnerabilities
**Vulnerability:** The FastAPI endpoints `/predict/image` and `/predict/colors` were vulnerable to several issues:
1. **Unbounded File Uploads (DoS):** They accepted `UploadFile` without checking the file size limit before loading the entire contents into memory.
2. **CPU Exhaustion (DoS):** The `colors` parameter in `/predict/colors` was an unconstrained integer which could lead to excessively large `n_clusters` for K-Means during palette extraction.
3. **Information Leakage (Stack Traces):** A global catch-all exception block (`except Exception as e`) exposed the raw internal exception `str(e)` in the `HTTPException` detail, leaking stack traces and potentially sensitive filesystem paths.
**Learning:** Default parameter validation and error handling in FastAPI is not sufficient out of the box for secure deployments. When combining web endpoints with heavy computational tasks (like image loading and ML model inference), unbound parameters and large payloads easily translate to DoS vectors. Furthermore, exposing raw exception strings from underlying ML libraries often reveals internal architecture or data schemas.
**Prevention:**
1. Always validate `UploadFile.size` before reading its contents into memory (e.g., limit to 10MB).
2. Constrain user-provided input that governs expensive processing using FastAPI's `Query` validation (e.g., `Query(default, ge=min, le=max)`).
3. Sanitize generic catch-all exception handlers in API routes. Log the detailed error internally (`traceback.print_exc()`) but always return a sanitized "Internal Server Error" message to the client.
