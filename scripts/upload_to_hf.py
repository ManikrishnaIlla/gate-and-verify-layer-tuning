"""
Upload a fine-tuned model folder (written by `run.py --save-model`) to the Hugging Face Hub with a model card
filled from its metadata.json. The repo is created PRIVATE by default; make it public on the website when ready.

    export HF_TOKEN=hf_...            # PowerShell: $env:HF_TOKEN="hf_..."   (never paste the token into a file)
    python scripts/upload_to_hf.py --model-dir results_m3/bert-large/mrpc/gate_verify/seed1001/model \
        --repo-id YOUR_USER/bert-large-mrpc-gate-verify --dry-run
    python scripts/upload_to_hf.py ... (same, without --dry-run)
"""
import argparse
import json
import os
import sys
from pathlib import Path
from string import Template

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "model_card_template.md"
REQUIRED = ["config.json", "metadata.json"]


def render_card(meta: dict, template: str, title: str = "") -> str:
    layers = meta.get("trained_layers_1_based")
    code = (meta.get("code") or {}).get("commit", "unknown")
    f1 = meta.get("final_f1")
    method = meta["method"]
    fields = {
        "title": title or f"BERT-large {meta['dataset'].upper()} ({method})",
        "base_model": meta["base_model"], "dataset": meta["dataset"].upper(),
        "method_text": "Gate-and-Verify Layer Tuning" if method == "gate_verify" else method,
        "metric_name": meta["metric_name"], "final_metric": f"{meta['final_metric']:.4f}",
        "final_f1": "-" if f1 is None else f"{f1:.4f}", "seed": meta["seed"],
        "layers_text": "all 24 (full fine-tuning)" if layers is None else " ".join(str(i) for i in layers) + " (of 24)",
        "fallback": "yes" if meta.get("fell_back_to_full_finetuning") else "no", "code_version": code,
    }
    return Template(template).substitute(fields)


def check_folder(model_dir: Path) -> list:
    problems = [f"missing {n}" for n in REQUIRED if not (model_dir / n).exists()]
    if not any((model_dir / n).exists() for n in ("model.safetensors", "pytorch_model.bin")):
        problems.append("missing model weights (model.safetensors)")
    if not (model_dir / "tokenizer_config.json").exists() and not (model_dir / "vocab.txt").exists():
        problems.append("missing tokenizer files")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--repo-id", required=True, help="USER/NAME on the Hub")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    ap.add_argument("--dry-run", action="store_true", help="check the folder and print the model card, upload nothing")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    d = Path(a.model_dir)
    problems = check_folder(d)
    if problems:
        sys.exit("cannot upload: " + "; ".join(problems))
    meta = json.loads((d / "metadata.json").read_text())
    card = render_card(meta, TEMPLATE.read_text(encoding="utf-8"), a.title)
    print(card)
    if a.dry_run:
        print("\n[dry run] nothing uploaded")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set the HF_TOKEN environment variable first (a Hugging Face access token with write permission)")
    from huggingface_hub import HfApi

    (d / "README.md").write_text(card, encoding="utf-8")
    api = HfApi(token=token)
    api.create_repo(a.repo_id, private=not a.public, exist_ok=True)
    api.upload_folder(folder_path=str(d), repo_id=a.repo_id, commit_message="Upload fine-tuned model")
    print(f"uploaded to https://huggingface.co/{a.repo_id} ({'public' if a.public else 'private'})")


if __name__ == "__main__":
    main()
