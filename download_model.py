"""Utility to download a Hugging Face repository into ./models.

Requires an HF token with access to the repo (set HF_TOKEN env var or use
huggingface-cli login). By default downloads openai/whisper-large-v3 into
models/stt/whisper-large-v3 without symlinks.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Download a Hugging Face repo into the local models folder."
	)
	parser.add_argument(
		"--model-id",
		default="openai/whisper-large-v3",
		help="Hugging Face repo id to download.",
	)
	parser.add_argument(
		"--revision",
		default="main",
		help="Revision (branch/tag/commit) to download.",
	)
	parser.add_argument(
		"--local-dir",
		default="models/stt/whisper-large-v3",
		help="Target directory (relative to project root or absolute).",
	)
	parser.add_argument(
		"--include",
		nargs="*",
		default=None,
		help="Optional glob patterns to include (e.g., *.safetensors *.json).",
	)
	parser.add_argument(
		"--no-resume",
		action="store_true",
		help="Disable resume; redownload even if files exist.",
	)
	parser.add_argument(
		"--token",
		default=os.environ.get("HF_TOKEN"),
		help="HF token; defaults to HF_TOKEN env var.",
	)
	return parser.parse_args()


def resolve_local_dir(local_dir: str) -> Path:
	base = Path(__file__).resolve().parent
	path = Path(local_dir)
	return (base / path).resolve() if not path.is_absolute() else path


def main() -> int:
	try:
		from huggingface_hub import snapshot_download
	except ImportError:
		print("huggingface_hub not installed. Run: pip install -U \"huggingface_hub[cli]\"", file=sys.stderr)
		return 1

	args = parse_args()
	target_dir = resolve_local_dir(args.local_dir)
	target_dir.mkdir(parents=True, exist_ok=True)

	if not args.token:
		print("HF token required. Set HF_TOKEN env var or pass --token.", file=sys.stderr)
		return 1

	print(f"Downloading {args.model_id} -> {target_dir}")
	try:
		snapshot_download(
			repo_id=args.model_id,
			revision=args.revision,
			token=args.token,
			local_dir=str(target_dir),
			local_dir_use_symlinks=False,
			allow_patterns=args.include,
			resume_download=not args.no_resume,
		)
	except Exception as exc:  # noqa: BLE001
		print(f"Download failed: {exc}", file=sys.stderr)
		return 1

	print("Done.")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
