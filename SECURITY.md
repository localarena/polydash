# Security Policy

> [!WARNING]
> **Early Beta — Not Production-Ready:** `polydash` `v0.1.0` is an early beta community preview provided **"as is"** without warranty or liability of any kind (see [LICENSE](./LICENSE)). It is intended strictly for trusted, private lab and homelab networks — do not expose it directly to untrusted networks or rely on it for production or mission-critical infrastructure. You are solely responsible for your deployment, access controls, and operational security.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a public GitHub issue:

- **GitHub Security Advisories (preferred):** [https://github.com/localarena/polydash/security/advisories/new](https://github.com/localarena/polydash/security/advisories/new)

Include as much detail as possible to reproduce the issue (affected endpoint/component, configuration flags, proof-of-concept steps, and impact assessment). We aim to acknowledge reports promptly and coordinate a fix before public disclosure.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Deployment Hardening Recommendations

`polydash` is designed for private lab clusters and enforces safe defaults:

1. **Keep loopback binding unless LAN access is required:** `BIND_HOST` and container publish flags default to `127.0.0.1`.
2. **Require read authentication behind TLS for LAN or remote access:** When binding to a non-loopback interface (`0.0.0.0`), enable `POLYDASH_AUTH_READ=1` with separated admin (`POLYDASH_TOKEN`) and least-privilege read (`POLYDASH_READ_TOKEN`) tokens, and terminate TLS at a trusted reverse proxy (`POLYDASH_PUBLIC_URL`, `POLYDASH_ALLOWED_ORIGINS`, and `POLYDASH_TRUST_PROXY=1` only when `polydash` is network-isolated behind that proxy).
3. **Use a dedicated read-only monitoring `SSH_DIR`:** Rather than mounting your full personal `~/.ssh` directory into containers, create a minimal dedicated directory (e.g., `~/.ssh-polydash`) containing only a dedicated monitoring key, `known_hosts`, and minimal SSH `config`, and pass `--ssh-dir ~/.ssh-polydash` or `SSH_DIR=~/.ssh-polydash`.
4. **Protect local state & secrets:** Never commit `.env`, `config/nodes.json`, `config/*.json` runtime state files, or SSH keys. `polydash` writes private configuration and runtime state atomically with `0600` file permissions and binds stored node/meter API secrets strictly to their configured origin.
5. **Isolate local appliance & smart-plug polling:** Plaintext HTTP Bearer credentials (such as LuceBox `:8081` API keys and `http-endpoint` Bearer API keys in `connection: "http"` mode, or Home Assistant / `http-json` bearer tokens when configured over HTTP) traverse your lab network in plaintext. By contrast, `meross-lan` transmits an MD5 request signature derived from the local signing key rather than sending the raw secret on the wire, though MD5-signed plaintext HTTP is still best kept off untrusted networks. Only enable local appliance and smart-plug credentials on a trusted, segmented private LAN or encrypted overlay (e.g., Tailscale / WireGuard).
