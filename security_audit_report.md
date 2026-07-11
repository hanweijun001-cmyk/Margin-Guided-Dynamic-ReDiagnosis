# Security and Privacy Audit Report

This report documents the security audit performed on the `github_release/` directory to ensure no private paths, credentials, passwords, or server configurations are leaked in the public repository.

---

## 1. Audit Scope & Keywords Scan
A recursive search was performed across all text files in the `github_release/` directory for the following sensitive identifiers:
* Credentials / Passwords: `password`, `passwd`, `API_KEY`, `token`, `secret`
* Server connections: `root@`, `connect.nmb1.seetacloud.com` (AutoDL)
* Local absolute paths: `C:\Users\Administrator`, `/root/autodl-tmp`
* Phone numbers: `17702290679`
* SSH keys / Private configurations: `ssh`

## 2. Scan Results
- **Sensitive Matches:** **0**. All private server credentials and SSH configurations are completely clean.
- **Paths:** No absolute paths were found in any code file. All file references use project-root relative pathing (`Path(__file__).resolve().parents[...]`).
- **Code Tokens:** The only match for the word `token` is a local loop variable checking dataset column names (`for token in ("acc", "vibration", ...)`) in `audit_paderborn.py`, which is verified safe.

## 3. Exclusion Rules Verified
The release folder excludes all of the following:
- `data/paderborn/raw/` and other raw training/evaluation sets (Paderborn raw files are ~25 GB).
- `.venv/` and other virtual environment setups.
- `__pycache__/` and `.pyc`/`.pyo` compiled outputs.
- `checkpoints/` and `.pt`/`.pth` binary weights.
- Local/private run logs.
