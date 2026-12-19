# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` (`main`) | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability in this project (including dependency issues, unsafe file handling, or privacy leaks), please **do not** open a public GitHub issue.

Instead, report it privately by emailing **ajinkyaingole328@gmail.com** with:
- A clear description of the vulnerability and potential impact
- Steps to reproduce or a minimal proof of concept
- Any suggested remediation, if known

You can expect an acknowledgment within a few business days and regular updates until the issue is resolved.

## Security & Privacy Practices

- Never commit `.env` files, API keys, certificates, tokens, or `mcp_config.json`.
- Do not upload or store sensitive biometric audio/video recordings in issues or pull requests.
- Temporary uploaded `.wav` files are git-ignored; in production multi-user deployments, isolate temporary files per session and delete them immediately after inference.
