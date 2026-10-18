"""
Trainer: runs any Policy (Gate-and-Verify or a baseline) with the same data,
optimizer, schedule and AMP settings, and carries out the policy's Actions.

It implements the `Services` protocol (shadow pass) and the probe runner.
"""

from __future__ import annotations

import copy
import itertools
import random
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from ..core.actions import Action, ActionKind, ProbePlan
from ..core.config import GVConfig, Schedule
from ..core.policy import Policy
from .evaluate import _to, evaluate
from .layers import count_trainable, layer_grad_norms, set_trainable

_SHADOW_SCALE = 1024.0


@dataclass
class TrainConfig:
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    epochs: int = 3
    accum_steps: int = 2
    use_amp: bool = True
    metric: str = "accuracy"
    max_steps: Optional[int] = None   # cap for smoke tests


def _cycle(loader) -> Iterator:
    while True:
        for b in loader:
            yield b


class Trainer:
    def __init__(self, model, policy: Policy, cfg: GVConfig, tcfg: TrainConfig,
                 train_loader, aux_loader, dev_loader, val_loader, device) -> None:
        self.model, self.policy, self.cfg, self.tcfg, self.device = model, policy, cfg, tcfg, device
        self.train_loader, self.dev_loader, self.val_loader = train_loader, dev_loader, val_loader
        self._aux = _cycle(aux_loader)
        steps_per_epoch = len(train_loader) // tcfg.accum_steps
        self.total_steps = steps_per_epoch * tcfg.epochs
        if tcfg.max_steps:
            self.total_steps = min(self.total_steps, tcfg.max_steps)
        self.schedule = Schedule.build(self.total_steps, cfg)
        self.amp = tcfg.use_amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
        warm = max(1, int(tcfg.warmup_ratio * self.total_steps))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min((s + 1) / warm, max(0.0, (self.total_steps - s) / max(1, self.total_steps - warm))))
        self.step_modes: List[str] = []   # "full" or "partial" per optimizer step
        self.probe_seconds = 0.0
        self.probe_steps_total = 0
        self.shadow_passes = 0
        self.history: List[Dict] = []

    # ------------------------------------------------------------ one microbatch
    def _loss(self, batch) -> torch.Tensor:
        b = _to(batch, self.device)
        y = b.pop("labels")
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
            logits = self.model(**b).logits
        return F.cross_entropy(logits.float(), y)

    # ---------------------------------------------------------- Services: shadow
    def shadow_layer_norms(self) -> Optional[Sequence[float]]:
        """Forward/backward on one fresh batch with every block differentiable; no step."""
        saved = [p.requires_grad for p in self.model.parameters()]
        saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()]
        was_training = self.model.training
        self.model.train()
        try:
            for p in self.model.parameters():
                p.requires_grad_(True)
                p.grad = None
            loss = self._loss(next(self._aux)) * _SHADOW_SCALE
            loss.backward()
            norms = layer_grad_norms(self.model, self.cfg.num_layers)
        finally:
            for p, rg, g in zip(self.model.parameters(), saved, saved_grads):
                p.requires_grad_(rg)
                p.grad = g
            self.model.train(was_training)
        self.shadow_passes += 1
        return None if norms is None else [n / _SHADOW_SCALE for n in norms]

    # --------------------------------------------------------------- probes
    def _opt_state_to(self, device) -> None:
        """Move the big per-parameter optimizer tensors (Adam moments) between devices."""
        for state in self.opt.state.values():
            for k, v in state.items():
                if torch.is_tensor(v) and v.dim() > 0:
                    state[k] = v.to(device)

    def run_probes(self, plan: ProbePlan) -> Dict[str, float]:
        """Paired short runs from the current weights. Same batches and dropout seed for every
        candidate; fresh AdamW; weights restored afterwards. Returns dev loss per candidate."""
        t0 = time.time()
        snapshot = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
        saved_rg = [p.requires_grad for p in self.model.parameters()]
        saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()]
        lr = self.opt.param_groups[0]["lr"]
        n_micro = plan.steps * self.tcfg.accum_steps
        batches = [next(self._aux) for _ in range(n_micro)]
        names = list(plan.candidates) + [plan.reference]
        losses: Dict[str, float] = {}
        rng_state = torch.get_rng_state()
        on_cuda = self.device.type == "cuda"
        self._opt_state_to("cpu")          # free ~2.7 GB (BERT-large) while the probe optimizers run
        if on_cuda:
            torch.cuda.empty_cache()
        try:
            for name in names:
                self.model.load_state_dict(snapshot)
                set_trainable(self.model, None if name == plan.reference else plan.candidates[name])
                opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                        lr=lr, weight_decay=self.tcfg.weight_decay)
                scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
                torch.manual_seed(plan.seed)
                self.model.train()
                for s in range(plan.steps):
                    for m in range(self.tcfg.accum_steps):
                        loss = self._loss(batches[s * self.tcfg.accum_steps + m]) / self.tcfg.accum_steps
                        scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                losses[name] = self._dev_loss()
                del opt, scaler
                for p in self.model.parameters():
                    p.grad = None
                if on_cuda:
                    torch.cuda.empty_cache()
        finally:
            self.model.load_state_dict(snapshot)
            for p, rg, g in zip(self.model.parameters(), saved_rg, saved_grads):
                p.requires_grad_(rg)
                p.grad = g
            torch.set_rng_state(rng_state)
            self._opt_state_to(self.device)
            if on_cuda:
                torch.cuda.empty_cache()
            self.model.train()
        self.probe_steps_total += plan.steps * len(names)
        self.probe_seconds += time.time() - t0
        return losses

    @torch.no_grad()
    def _dev_loss(self) -> float:
        return evaluate(self.model, self.dev_loader, self.device, self.tcfg.metric, self.amp)["loss"]

    # ------------------------------------------------------------ act on policy
    def _apply(self, action: Action, step: int) -> None:
        if action.kind == ActionKind.SET_TRAINABLE:
            set_trainable(self.model, action.layers)
            self.opt.zero_grad(set_to_none=True)
            self.history.append({"step": step, "set_trainable": None if action.layers is None else sorted(action.layers),
                                 "note": action.note})

    def _decide(self, step: int) -> None:
        action = self.policy.on_decision(step, self)
        if action.kind == ActionKind.RUN_PROBES:
            losses = self.run_probes(action.plan)
            self.history.append({"step": step, "probe_losses": losses})
            action = self.policy.on_probe_result(step, losses)
        self._apply(action, step)

    # ----------------------------------------------------------------- fit
    def fit(self) -> Dict:
        init = self.policy.initial_layers()
        set_trainable(self.model, init)
        self.model.to(self.device)
        self.model.train()
        step, micro, t0 = 0, 0, time.time()
        peak0 = torch.cuda.max_memory_allocated() if self.device.type == "cuda" else 0
        done = False
        for _ in range(self.tcfg.epochs):
            for batch in self.train_loader:
                loss = self._loss(batch) / self.tcfg.accum_steps
                self.scaler.scale(loss).backward()
                micro += 1
                if micro % self.tcfg.accum_steps:
                    continue
                self.scaler.unscale_(self.opt)
                step += 1
                if self.policy.wants_observations and step % self.schedule.observe_every == 0:
                    self.policy.on_observation(step, layer_grad_norms(self.model, self.cfg.num_layers))
                self.scaler.step(self.opt)
                self.scaler.update()
                self.sched.step()
                self.opt.zero_grad(set_to_none=True)
                all_on = all(p.requires_grad for p in self.model.parameters())
                self.step_modes.append("full" if all_on else "partial")
                if step % self.schedule.decide_every == 0 and step < self.total_steps:
                    self._decide(step)
                if step >= self.total_steps:
                    done = True
                    break
            if done:
                break
        wall = time.time() - t0
        final = evaluate(self.model, self.val_loader, self.device, self.tcfg.metric, self.amp)
        n_partial = sum(1 for m in self.step_modes if m == "partial")
        return {
            "final_metric": final["metric"], "final_loss": final["loss"], "metric_name": self.tcfg.metric,
            "wall_seconds": wall, "probe_seconds": self.probe_seconds, "probe_steps": self.probe_steps_total,
            "shadow_passes": self.shadow_passes, "total_steps": step,
            "partial_step_fraction": n_partial / max(1, len(self.step_modes)),
            "final_trainable_params": count_trainable(self.model),
            "peak_mem_mb": (torch.cuda.max_memory_allocated() - peak0) / 2**20 if self.device.type == "cuda" else 0.0,
            "history": self.history, "events": self.policy.log.as_dicts(),
        }
