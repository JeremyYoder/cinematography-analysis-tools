## 2024-06-16 - API CORS and DoS Vulnerability
**Vulnerability:** The API endpoint used a hardcoded `allow_origins=["*"]` for CORS and lacked a strict file size limit on image uploads.
**Learning:** Hardcoding `["*"]` for CORS allows any domain to send cross-origin requests, leading to potential CSRF and data exposure. Lack of a file size limit leaves the API endpoints vulnerable to memory exhaustion DoS attacks.
**Prevention:** Always make CORS configurable using environment variables (e.g., `os.getenv("CORS_ORIGINS", "*").split(",")`) so administrators can restrict origins in production. Always validate file size on uploads using `getattr(file, "size", None) or 0` to prevent memory issues.
