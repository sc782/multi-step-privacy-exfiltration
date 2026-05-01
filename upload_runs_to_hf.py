"""Upload agentdojo run trajectories to a Hugging Face Dataset repo."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload run trajectories to Hugging Face Datasets.")
    parser.add_argument(
        "--repo-id",
        default="nike7788/agentdojo-trajectories",
        help="HF dataset repo ID (e.g., nike7788/agentdojo-trajectories)",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Path to the runs directory (default: runs)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3.5-9B", "gemma-4-E4B-it"],
        help="Model subdirectories to upload (default: qwen3.5-9B gemma-4-E4B-it)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the dataset repo as private",
    )
    args = parser.parse_args()

    api = HfApi()
    runs_dir = Path(args.runs_dir)

    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True, private=args.private)
    print(f"Dataset repo ready: https://huggingface.co/datasets/{args.repo_id}")

    models_to_upload = [m for m in args.models if (runs_dir / m).exists()]
    skipped = set(args.models) - set(models_to_upload)
    for m in skipped:
        print(f"Skipping {m}: directory {runs_dir / m} not found")

    n_files = sum(1 for m in models_to_upload for _ in (runs_dir / m).rglob("*.json"))
    print(f"Uploading {n_files} files for models: {models_to_upload}")

    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(runs_dir),
        allow_patterns=[f"{m}/**" for m in models_to_upload],
    )

    print(f"\nAll uploads complete. View at: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
