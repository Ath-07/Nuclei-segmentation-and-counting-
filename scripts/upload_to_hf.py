"""Upload the inference files to a Hugging Face model repository.

Reads `HF_TOKEN` and `HF_MODEL_REPO` from the project-root `.env` file.
No token value is printed or written anywhere.

Usage:

    python scripts/upload_to_hf.py
    python scripts/upload_to_hf.py --dry-run

Expected `.env` contents:

    HF_TOKEN=hf_...
    HF_MODEL_REPO=username/repo-name
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

# Destination filename in the HF model repo -> local source file.
UPLOADS: dict[str, Path] = {
    "best_maskrcnn.pth": PROJECT_ROOT / "cell_nuclei_quantification" / "weights" / "best_maskrcnn.pth",
    "config.yaml": PROJECT_ROOT / "configs" / "config.yaml",
}


def load_dotenv_file(path: Path = ENV_PATH) -> None:
    """Load simple KEY=VALUE lines from .env without overriding real env vars."""
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def get_settings() -> tuple[str, str]:
    load_dotenv_file()

    token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = os.environ.get("HF_MODEL_REPO", "").strip().strip("/")
    if repo_id.startswith("https://huggingface.co/"):
        repo_id = repo_id.removeprefix("https://huggingface.co/").strip("/")

    return token, repo_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check .env and local files only; do not upload",
    )
    args = parser.parse_args()

    token, repo_id = get_settings()

    print(f"HF_TOKEN loaded: {'yes' if token else 'no'}")
    print(f"HF model repo: {repo_id or '<missing>'}")

    if not repo_id or "/" not in repo_id:
        raise SystemExit(
            "HF_MODEL_REPO must be set to a full repo id, e.g. username/repo-name."
        )

    missing = [
        f"  {path_in_repo}: {local_path}"
        for path_in_repo, local_path in UPLOADS.items()
        if not local_path.is_file()
    ]
    if missing:
        raise SystemExit("Missing local files:\n" + "\n".join(missing))

    for path_in_repo, local_path in UPLOADS.items():
        size_mb = local_path.stat().st_size / 1e6
        print(f"Ready: {path_in_repo} <- {local_path.relative_to(PROJECT_ROOT)} ({size_mb:.1f} MB)")

    if args.dry_run:
        print("Dry run complete; no upload performed.")
        return

    if not token:
        raise SystemExit("HF_TOKEN is missing from .env or the environment.")

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run: python -m pip install huggingface_hub"
        ) from exc

    private = os.environ.get("HF_REPO_PRIVATE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    api = HfApi(token=token)

    print(f"Ensuring model repo exists: {repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        exist_ok=True,
        private=private,
    )

    for path_in_repo, local_path in UPLOADS.items():
        print(f"Uploading {path_in_repo} ...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {path_in_repo}",
        )

    print(f"Upload complete: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
