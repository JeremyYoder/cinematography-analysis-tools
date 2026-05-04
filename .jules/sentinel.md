## 2024-05-24 - Arbitrary file deletion via hardcoded temporary directories
**Vulnerability:** `get-heatmaps.py` hardcoded a temporary directory path (`path_img/'train'`) and subsequently deleted it via `shutil.rmtree` at the end of the script. This created an arbitrary file deletion vulnerability if the user already had a directory named `train` within the provided image path, which would be destroyed without warning. Furthermore, the cleanup code was not wrapped in a `finally` block, meaning any exception during heatmap generation would leave files trapped inside the dummy directory.
**Learning:** Hardcoding temporary directory names in user-provided paths is dangerous, especially when combined with recursive deletion tools like `rmtree`. This pattern assumes full ownership of the filesystem namespace and neglects the possibility of collisions with user data.
**Prevention:** Always use dynamic temporary directory provisioning (e.g., `tempfile.mkdtemp`) to guarantee unique paths and prevent namespace collisions. Additionally, always wrap operations that modify user state or files in `try...finally` blocks to ensure deterministic cleanup and safe restoration of user state, even in the event of errors or exceptions.

## 2024-05-24 - API DoS and Information Leakage Vulnerabilities
**Vulnerability:**
1. Unbounded File Upload DoS: The `/predict/image` and `/predict/colors` endpoints read uploaded files completely into memory (`await file.read()`) without any size limits, allowing an attacker to OOM the server.
2. K-Means Compute DoS: The `/predict/colors` endpoint accepted any integer for `colors` (including very large numbers), which could cause K-Means clustering to hang and exhaust CPU resources.
3. Information Leakage: Generic catch-all exception handlers exposed internal exception details (`str(e)`) to the user in a 500 status code response.
**Learning:**
APIs should never blindly trust client inputs. Unbounded resources (like file uploads into memory or heavy algorithms driven by user-supplied iterations) are classic DoS vectors. Furthermore, exposing raw stack traces or internal exception messages aids attackers in mapping out the system or finding subsequent vulnerabilities.
**Prevention:**
Enforce strict file size limits on file uploads by verifying `file.size` before reading. Add strict boundary constraints (`Query(ge=1, le=20)`) to input parameters that control computationally heavy operations. Finally, always sanitize unexpected error responses into generic "Internal Server Error" messages to avoid exposing sensitive internal information.
