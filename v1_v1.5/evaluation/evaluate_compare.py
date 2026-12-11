"""
ASR Backend Comparison Evaluator.

Runs both backends on the same samples using their own transcript files.
Missing transcripts stop the comparison before either backend is scored.

Usage:
    python evaluate_compare.py --task backchannel --root_dir /path/to/data/icc_backchannel
    python evaluate_compare.py --task pause_handling --root_dir /path/to/data/candor_pause_handling
    python evaluate_compare.py --task user_interruption --root_dir /path/to/data/synthetic_user_interruption

Backends compared: mlx (whisper-large-v3), assemblyai
"""

import argparse
import os
from pathlib import Path


BACKENDS = {
    "mlx": "output_mlx.json",
    "assemblyai": "output_assemblyai.json",
}


def find_samples(task: str, root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"Not a dataset directory: {root}")

    if task == "user_interruption":
        # The interruption evaluator supports nested sample directories.
        markers = {"interrupt.json", "output.wav", "output.json", *BACKENDS.values()}
        samples = []
        for directory, children, files in os.walk(root):
            children[:] = [child for child in children if not child.startswith(".")]
            path = Path(directory)
            if path != root and markers.intersection(files):
                samples.append(path)
    else:
        samples = [
            path for path in root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
            and (task != "backchannel" or path.name.isdigit())
        ]
    if not samples:
        raise ValueError(f"No {task} samples found under {root}")
    return sorted(samples)


def require_transcripts(root: Path, samples: list[Path]) -> None:
    missing = []
    for backend, filename in BACKENDS.items():
        absent = [str(sample.relative_to(root)) for sample in samples
                  if not (sample / filename).is_file()]
        if absent:
            missing.append(f"{backend} missing {filename} for: {', '.join(absent)}")
    if missing:
        raise ValueError("Missing backend transcripts; no scores produced. "
                         + "; ".join(missing))


def run_evaluation(task: str, root_dir: str, sample_dirs: list[Path], transcript_name: str):
    options = dict(sample_dirs=sample_dirs, transcript_name=transcript_name)

    if task == "backchannel":
        from eval_backchannel import eval_backchannel
        eval_backchannel(root_dir, **options)
    elif task == "pause_handling":
        from eval_pause_handling import eval_pause_handling
        eval_pause_handling(root_dir, **options)
    elif task == "smooth_turn_taking":
        from eval_smooth_turn_taking import eval_smooth_turn_taking
        eval_smooth_turn_taking(root_dir, **options)
    elif task == "user_interruption":
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        from eval_user_interruption import eval_user_interruption
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        eval_user_interruption(root_dir, client, save_ratings=False, **options)


def main():
    parser = argparse.ArgumentParser(description="Compare ASR backends on evaluation metrics.")
    parser.add_argument("--task", type=str, required=True,
                        choices=["backchannel", "pause_handling", "smooth_turn_taking", "user_interruption"])
    parser.add_argument("--root_dir", type=str, required=True)
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Task: {args.task} | Root: {args.root_dir}")
    print(f"{'='*60}\n")

    root = Path(args.root_dir)
    try:
        samples = find_samples(args.task, root)
        require_transcripts(root, samples)
    except ValueError as exc:
        parser.error(str(exc))

    for backend_name, backend_json in BACKENDS.items():
        print(f"\nBackend: {backend_name.upper()} ({backend_json}) — {len(samples)} paired samples")
        run_evaluation(args.task, args.root_dir, samples, backend_json)

    print(f"\n{'='*60}")
    print("Comparison complete.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
