"""
Run one (model, dataset, method, seed) experiment, or a whole grid.

  python -m gate_verify.experiments.run --dataset mrpc --methods gate_verify full_ft fixed_middle_k --seeds 42 123 2024

Writes results/<model>/<dataset>/<method>/seed<seed>/{result.json,events.jsonl}; finished runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

from ..baselines.policies import build_policy
from ..core.config import GVConfig, Schedule
from ..core.events import EventLog
from ..training.energy import EnergySampler
from .data import DATASETS, MODELS, build_loaders
from .data import DATASETS, MODELS, build_loaders
from .provenance import collect as collect_provenance


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def committed_layers(events):
    """0-based layers the run trained after its first commit (or from step 0 for the fixed baselines),
    sorted; None if it never committed (fell back to full fine-tuning, or full fine-tuning itself)."""
    for e in events:
        if e["kind"] in ("commit", "fixed_layers"):
            return sorted(e["layers"])
    return None


def save_model(model, hf_name: str, path: Path, res: dict) -> dict:
    """Write the fine-tuned model (weights, config, tokenizer) plus a small metadata.json. It runs after the
    final GLUE-validation score has been computed, so saving cannot influence the result."""
    from transformers import AutoTokenizer

    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path, safe_serialization=True)
    AutoTokenizer.from_pretrained(hf_name).save_pretrained(path)
    layers = committed_layers(res["events"])
    meta = {"base_model": hf_name, "dataset": res["dataset"], "method": res["method"], "seed": res["seed"],
            "metric_name": res["metric_name"], "final_metric": res["final_metric"], "final_f1": res.get("final_f1"),
            "trained_layers_1_based": None if layers is None else [i + 1 for i in layers],
            "fell_back_to_full_finetuning": any(e["kind"] == "fallback" for e in res["events"]),
            "code": res.get("provenance", {}).get("code"), "config": res["config"], "train_config": res["train_config"]}
    (path / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"path": str(path), "metadata": "metadata.json"}


def run_one(args, dataset: str, method: str, seed: int) -> dict:
    import gc
    import torch
    from transformers import AutoModelForSequenceClassification

    from ..training.trainer import TrainConfig, Trainer

    out = Path(args.out) / args.model / dataset / method / f"seed{seed}"
    if (out / "result.json").exists() and not args.force:
        print(f"[skip] {out}")
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = torch.device(args.device)
    mm = MODELS[args.model]
    train, aux, dev, val = build_loaders(args.model, dataset, args.micro_batch, args.eval_batch)
    total = (len(train) // args.accum) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    # a probe candidate costs `probe_steps` optimizer steps; keep it ~10% of the run, within [20, 100]
    probe_steps = args.probe_steps or max(20, min(100, total // 10))
    cfg = GVConfig(num_layers=mm["layers"], k=args.k, seed=seed, probe_steps=probe_steps,
                   verify_tol_rel=args.tol, tie_prefers=args.tie_prefers,
                                    controls=tuple(args.controls), probe_warm_start=not args.cold_probes)
    model = AutoModelForSequenceClassification.from_pretrained(mm["hf"], num_labels=2)
    tcfg = TrainConfig(lr=args.lr, epochs=args.epochs, accum_steps=args.accum, use_amp=not args.no_amp,
                        metric=DATASETS[dataset]["metric"], max_steps=args.max_steps, clip_norm=args.clip_norm)
    steps = (len(train) // tcfg.accum_steps) * tcfg.epochs
    policy = build_policy(method, cfg, Schedule.build(min(steps, tcfg.max_steps or steps), cfg))
    model.to(device)
    trainer = Trainer(model, policy, cfg, tcfg, train, aux, dev, val, device)
    sampler = EnergySampler.for_device(device) if args.energy else None
    if sampler is not None:
        sampler.measure_idle()          # a few seconds before the run; on a shared card this is other users' load
        sampler.start()
    try:
        res = trainer.fit()
    finally:
        energy = sampler.stop() if sampler is not None else None
    if energy is not None:
        res["energy"] = energy          # the whole fit(): training, probes, shadow passes, dev-curve evals, final eval
    res.update(dataset=dataset, method=method, seed=seed, model=args.model, config=cfg.to_dict(),
               train_config=asdict(tcfg), provenance=collect_provenance({"args": vars(args)}))
    if args.save_model:                 # before result.json is written, so a failed save is not skipped as "done"
        res["saved_model"] = save_model(model, mm["hf"], out / "model", res)
    policy.log.dump_jsonl(out / "events.jsonl")
    (out / "result.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"[done] {dataset} {method} seed={seed} {res['metric_name']}={res['final_metric']:.4f} "
          f"wall={res['wall_seconds']:.0f}s partial={res['partial_step_fraction']:.2f}")
    del trainer, model, policy      # the Trainer's LR scheduler closes over `self`, so only gc frees it
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-large", choices=list(MODELS))
    ap.add_argument("--dataset", nargs="+", default=["mrpc"], choices=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=["gate_verify", "full_ft", "fixed_middle_k",
                                                      "fixed_random_k", "fixed_time_top_k_25"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--probe-steps", type=int, default=None, help="default: 10%% of run, clipped to [20,100]")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--tie-prefers", default="top_k", choices=["top_k", "middle_k"])
    ap.add_argument("--controls", nargs="*", default=[])
    ap.add_argument("--max-steps", type=int, default=None, help="cap for smoke tests")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results_gv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--clip-norm", type=float, default=None, help="clip the total gradient norm (default: off)")
    ap.add_argument("--energy", action="store_true", help="sample GPU power (needs nvidia-ml-py); use a free GPU")
    ap.add_argument("--save-model", action="store_true", help="write the fine-tuned model to <run dir>/model")
    ap.add_argument("--cold-probes", action="store_true", help="old behaviour: every probe starts a fresh AdamW")
    args = ap.parse_args()
    t0 = time.time()
    for ds in args.dataset:
        for seed in args.seeds:
            for m in args.methods:
                run_one(args, ds, m, seed)
    print(f"all done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
