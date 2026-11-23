import os
import shutil
import subprocess
from pathlib import Path


def load_env(env_path: Path) -> None:
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)


def resolve_ipsolver_dir() -> Path:
    env_override = os.environ.get("IPSOLVER_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return Path(__file__).resolve().parent


def redact(text: str, secret: str | None) -> str:
    if not text or not secret:
        return text
    return text.replace(secret, "***")


def sanitize_output(text: str, git_password: str | None, push_url: str) -> str:
    cleaned = redact(text, git_password)
    cleaned = redact(cleaned, push_url)
    return cleaned


def main() -> None:
    ipsolver_dir = resolve_ipsolver_dir()
    load_env(ipsolver_dir / ".env")
    load_env(Path.cwd() / ".env")

    # Re-apply IPSOLVER_DIR if loaded from .env and not explicitly set before
    if (
        os.environ.get("IPSOLVER_DIR")
        and Path(__file__).resolve().parent
        != Path(os.environ["IPSOLVER_DIR"]).expanduser().resolve()
    ):
        ipsolver_dir = Path(os.environ["IPSOLVER_DIR"]).expanduser().resolve()

    container_name = os.environ.get("SANDBOX_CONTAINER", "sandbox")
    sandbox_workspace = os.environ.get("SANDBOX_WORKSPACE", "/workspace")
    export_dir = ipsolver_dir.parent / "workspace_export"
    raw_dir = ipsolver_dir.parent / "_workspace_cp_tmp"

    remote_url = os.environ.get("GIT_REMOTE_URL")
    git_password = os.environ.get("GIT_PASSWORD")

    if not remote_url:
        print("Error: GIT_REMOTE_URL is not set.")
        return

    # 1. Copy sandbox workspace (including its existing .git repo) next to ipsolver
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    if export_dir.exists():
        shutil.rmtree(export_dir)

    print(f"Copying '{container_name}:{sandbox_workspace}' to '{export_dir}'...")
    cp_res = run_cmd(
        ["docker", "cp", f"{container_name}:{sandbox_workspace}", str(raw_dir)]
    )
    if cp_res.returncode != 0:
        print("Error copying workspace:", cp_res.stderr.strip())
        return

    shutil.copytree(raw_dir, export_dir, symlinks=True)
    shutil.rmtree(raw_dir)

    if not (export_dir / ".git").exists():
        print("Error: Exported workspace does not contain a .git directory.")
        return

    # 2. Verify Git status/branch and point origin to target remote
    branch_res = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=export_dir)
    branch = branch_res.stdout.strip() or "main"

    status_res = run_cmd(["git", "status", "--short"], cwd=export_dir)
    print(f"Exported branch: '{branch}'")
    if status_res.stdout.strip():
        print("Uncommitted changes in exported workspace:")
        print(status_res.stdout.strip())

    push_url = remote_url
    if git_password and "https://" in remote_url:
        _, rest = remote_url.split("https://", 1)
        push_url = f"https://x-access-token:{git_password}@{rest}"

    existing_origin = run_cmd(["git", "remote", "get-url", "origin"], cwd=export_dir)
    if existing_origin.returncode == 0:
        run_cmd(["git", "remote", "set-url", "origin", push_url], cwd=export_dir)
    else:
        run_cmd(["git", "remote", "add", "origin", push_url], cwd=export_dir)

    # 3. Push the exported repository and always reset origin URL
    print(f"Pushing '{branch}' to {remote_url}...")
    try:
        push_res = run_cmd(["git", "push", "-u", "origin", branch], cwd=export_dir)
    finally:
        run_cmd(["git", "remote", "set-url", "origin", remote_url], cwd=export_dir)

    if push_res.returncode == 0:
        print(f"Done. Pushed '{export_dir}' ({branch}) to {remote_url}.")
    else:
        safe_err = sanitize_output(push_res.stderr.strip(), git_password, push_url)
        print("Push failed:", safe_err)


if __name__ == "__main__":
    main()
