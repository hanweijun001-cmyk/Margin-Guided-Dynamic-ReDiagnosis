# GitHub Upload Guide

This document contains step-by-step instructions to initialize and upload this public release folder to GitHub.

---

## Instructions

Open PowerShell and run the following commands:

```powershell
# 1. Navigate to the release directory
cd "C:\Users\Administrator\Desktop\AdaptiveDiagnosis\github_release"

# 2. Initialize a local git repository
git init

# 3. Add all files to staging (respecting the .gitignore)
git add .

# 4. Commit the initial files
git commit -m "Initial public release"

# 5. Rename default branch to main
git branch -M main

# 6. Add your GitHub repository remote (replace <YOUR_REPO_URL> with the actual link, e.g. https://github.com/username/Margin-Guided-Dynamic-ReDiagnosis.git)
# git remote add origin <YOUR_REPO_URL>

# 7. Push to the remote repository
# git push -u origin main
```

---

> [!WARNING]
> Do **NOT** push until:
> 1. You create the repository on GitHub under the name `Margin-Guided-Dynamic-ReDiagnosis`.
> 2. You obtain the final approval from **Danni Zhang** (the corresponding author).
