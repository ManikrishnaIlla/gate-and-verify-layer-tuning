"""
Check a result.json from the server smoke run: the new logging really recorded what it should have.
    python scripts/check_smoke_result.py results_smoke/bert-large/mrpc/gate_verify/seed1/result.json [--energy] [--model]
Exit code 0 = all checks pass.
"""
import argparse
import json
import sys
from pathlib import Path


def check(res: dict, expect_energy: bool, model_dir: Path = None) -> list:
    bad = []
    if not res.get("peak_mem_mb", 0) > 0:
        bad.append("peak_mem_mb is 0: the memory fix did not take effect on this GPU")
    if "train_full" not in (res.get("peak_mem_by_phase_mb") or {}):
        bad.append("no train_full memory phase recorded")
    if not res.get("static_mem_mb", 0) > 0:
        bad.append("static_mem_mb is 0")
    if len(res.get("grad_norm_trace", [])) != res.get("total_steps"):
        bad.append("grad_norm_trace length differs from total_steps")
    if len(res.get("curve", [])) < 2:
        bad.append("curve has fewer than 2 points")
    commit = (res.get("provenance", {}).get("code") or {}).get("commit", "unknown")
    if commit in ("unknown", ""):
        bad.append("provenance has no code version (write CODE_VERSION.txt before copying)")
    if expect_energy:
        e = res.get("energy") or {}
        if not e.get("available"):
            bad.append(f"energy not available: {e.get('reason', 'missing')} (pip install nvidia-ml-py)")
        elif not e.get("gpu_energy_j", 0) > 0:
            bad.append("energy sampled but 0 J")
    if model_dir is not None:
        for name in ("config.json", "metadata.json", "model.safetensors"):
            if not (model_dir / name).exists():
                bad.append(f"saved model is missing {name}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--model", action="store_true")
    a = ap.parse_args()
    p = Path(a.result)
    bad = check(json.loads(p.read_text()), a.energy, p.parent / "model" if a.model else None)
    for b in bad:
        print("FAIL:", b)
    print("smoke result OK" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
