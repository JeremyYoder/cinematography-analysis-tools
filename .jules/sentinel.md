## 2024-05-24 - Arbitrary file deletion via hardcoded temporary directories
**Vulnerability:** `get-heatmaps.py` hardcoded a temporary directory path (`path_img/'train'`) and subsequently deleted it via `shutil.rmtree` at the end of the script. This created an arbitrary file deletion vulnerability if the user already had a directory named `train` within the provided image path, which would be destroyed without warning. Furthermore, the cleanup code was not wrapped in a `finally` block, meaning any exception during heatmap generation would leave files trapped inside the dummy directory.
**Learning:** Hardcoding temporary directory names in user-provided paths is dangerous, especially when combined with recursive deletion tools like `rmtree`. This pattern assumes full ownership of the filesystem namespace and neglects the possibility of collisions with user data.
**Prevention:** Always use dynamic temporary directory provisioning (e.g., `tempfile.mkdtemp`) to guarantee unique paths and prevent namespace collisions. Additionally, always wrap operations that modify user state or files in `try...finally` blocks to ensure deterministic cleanup and safe restoration of user state, even in the event of errors or exceptions.

## 2025-02-14 - FastApi TestClient Dependency Resolution
**Vulnerability:** FastApi test failures during security verification.
**Learning:** `fastapi.testclient.TestClient` explicitly requires `httpx` installed in newer Starlette versions.
**Prevention:** Ensure `httpx` is pip installed alongside `fastapi` before running test suites calling `TestClient`.
