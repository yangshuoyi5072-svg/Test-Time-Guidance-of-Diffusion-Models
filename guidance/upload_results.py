import os
import subprocess
import sys

def run_cmd(cmd):
    print(f"+ {cmd}")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    return res.returncode

def main():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token and len(sys.argv) > 1:
        token = sys.argv[1].strip()

    if not token:
        print("ERROR: GITHUB_TOKEN environment variable is not set!")
        sys.exit(1)

    repo = "yangshuoyi5072-svg/Test-Time-Guidance-of-Diffusion-Models"
    remote_url = f"https://{token}@github.com/{repo}.git"

    if not os.path.exists("outputs"):
        print("Warning: outputs/ directory does not exist! Creating dummy to verify connection.")
        os.makedirs("outputs", exist_ok=True)

    print("\n--- Initializing Git Push ---")
    run_cmd("git init")
    run_cmd("git config user.name 'DavisAI Runner'")
    run_cmd("git config user.email 'runner@davisai.internal'")
    run_cmd(f"git remote remove origin 2>/dev/null || true")
    run_cmd(f"git remote add origin {remote_url}")
    
    # Switch to results branch
    run_cmd("git checkout -B results")
    run_cmd("git add -f outputs/")
    if os.path.exists("figures"):
        run_cmd("git add -f figures/")
    
    commit_res = run_cmd("git commit -m 'Add experiment outputs from GPU run'")
    print("\n--- Pushing to GitHub (branch: results) ---")
    ret = run_cmd("git push -u origin results --force")

    if ret == 0:
        print("\n=======================================================")
        print(" SUCCESS: All experiment outputs pushed to GitHub!")
        print(f" View at: https://github.com/{repo}/tree/results")
        print("=======================================================\n")
    else:
        print("\nERROR: Failed to push to GitHub. Please check token permissions.")
        sys.exit(ret)

if __name__ == "__main__":
    main()
