# Security Policy

## Supported Versions
We patch active security vulnerabilities for the following releases:

| Version | Supported |
| :--- | :---: |
| 1.1.x | Yes |
| 1.0.x | No |

## Reporting a Vulnerability

We take the security of this project seriously. If you find a security vulnerability, please do not disclose it publicly on the Github issue tracker. Instead, report it directly to the repository maintainers.

### Security Guarantees in Current Implementation:
*   **Localhost Isolation**: The backend server is configured to bind to `127.0.0.1` by default, protecting local vector databases and API routes from external network scans.
*   **CORS Origins**: Scoped strictly to Chrome Extension context IDs (`chrome-extension://.*`), preventing malicious websites from hitting the local server.
*   **Token Redaction**: The custom logging system intercepts and redacts API tokens and gated credentials (like `HF_TOKEN` and `GEMINI_API_KEY`) to prevent them from slipping into logs.
