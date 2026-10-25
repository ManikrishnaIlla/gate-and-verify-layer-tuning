"""
One command that says whether the repo is ready to copy to the server.   Run it in the project venv:

    python scripts/verify_all.py

  1. every .py file compiles
  2. repo hygiene: nothing that must never be committed or copied (credentials, venv, checkpoints, zips, big files)
  3. the whole test suite
  4. a checklist: each known bug / feature has its regression test and it PASSED
Exit code 0 only if everything passes. Tests that need torch/transformers count as NOT RUN if they are missing.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"venv", ".venv", "__pycache__", ".git", ".pytest_cache", "node_modules", "results", "wandb"}
FORBIDDEN_NAMES = {"env.sh", "ssh_lovegood_connection.md", ".env", "tree.txt", "repo.txt", "CODE_VERSION.txt"}
FORBIDDEN_SUFFIXES = (".zip", ".tgz", ".tar", ".gz", ".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".onnx", ".log")
FORBIDDEN_DIRS = {"venv", ".venv", "results", "results_gv", "results_m3", "results_smoke", "wandb", "checkpoints"}
MAX_BYTES = 5 * 1024 * 1024
SECRET_PATTERNS = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
                                           r"AKIA[0-9A-Z]{16}", r"(?i)password\s*[:=]\s*\S{4,}")]
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".toml", ".cfg", ".json", ".yml", ".yaml", ".example", ".tex"}

# regression checklist: label -> test function names that must have PASSED
CHECKLIST = {
    "bug 1  memory read from the right GPU": ["test_flush_peak_uses_the_trainers_device", "test_result_has_memory_fields_on_cpu"],
    "bugs 2+3  15%/25%/30% rounding": ["test_fraction_rounding_regression"],
    "bug 4  optimizer state of frozen layers freed": ["test_commit_frees_optimizer_state_of_frozen_layers"],
    "bug 5  audit compares with the Top-8 at commit": ["test_auditor_reference_is_commit_time_topk_not_chosen_set",
                                                        "test_controller_middle_commit_no_false_drift"],
    "bug 6  probes start from the real Adam moments": ["test_probe_optimizer_warm_starts_from_real_state",
                                                       "test_probe_optimizer_cold_when_disabled"],
    "bug 7  sample std in the summary": ["test_summarize_uses_sample_std"],
    "bug 8  gate ignores decisions without observations": ["test_gate_ignores_decisions_without_observations"],
    "controls  last-8 / first-8 / bottom-8 after warm-up": ["test_positional_selectors",
                                                            "test_fixed_time_variants_commit_at_nominal_fraction"],
    "F1 metric": ["test_f1_binary"],
    "logging  curves, gradient norms, clipping": ["test_fit_records_curve_and_grad_norms",
                                                  "test_clip_and_norm_returns_preclip_norm_and_clips",
                                                  "test_result_is_json_serialisable"],
    "energy sampler + provenance": ["test_energy_sampler_integrates_power", "test_physical_gpu_index_maps_cuda_visible_devices",
                                    "test_provenance_collect_outside_git", "test_provenance_reads_code_version_file"],
    "end-to-end tiny run + model save/reload": ["test_smoke_end_to_end_fields", "test_save_model_roundtrip"],
    "paper tables and figures": ["test_table_main_sample_std_and_paired_ci", "test_table_cost_and_layers",
                                 "test_figure_scripts_run"],
    "data checks + upload card": ["test_duplicate_report", "test_model_card_renders"],
}


def candidate_files():
    """Files that would be committed (git, honouring .gitignore) or, without git, everything outside SKIP_DIRS."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
        if out.returncode == 0 and out.stdout.strip():
            return [ROOT / p for p in out.stdout.splitlines() if (ROOT / p).is_file()], "git"
    except Exception:
        pass
    files = [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)]
    return files, "walk (no git: venv and caches skipped)"


def check_compile():
    bad = []
    for p in ROOT.rglob("*.py"):
        if set(p.relative_to(ROOT).parts) & SKIP_DIRS:
            continue
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except (SyntaxError, ValueError) as e:
            bad.append(f"{p.relative_to(ROOT)}: {e}")
    return bad


def check_hygiene():
    files, how = candidate_files()
    bad = []
    for p in files:
        rel = p.relative_to(ROOT)
        parts = set(rel.parts[:-1])
        if p.name in FORBIDDEN_NAMES and not p.name.endswith(".example"):
            bad.append(f"{rel}: must never be committed or copied")
        elif p.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad.append(f"{rel}: archive/checkpoint/log file (add to .gitignore)")
        elif parts & FORBIDDEN_DIRS:
            bad.append(f"{rel}: inside a folder that must be ignored ({sorted(parts & FORBIDDEN_DIRS)[0]}/)")
        elif p.stat().st_size > MAX_BYTES:
            bad.append(f"{rel}: larger than 5 MB")
        elif p.suffix in TEXT_SUFFIXES and not p.name.endswith(".example"):
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    bad.append(f"{rel}: looks like it contains a credential ({pat.pattern[:18]}...)")
                    break
    return bad[:40] + ([f"... and {len(bad) - 40} more"] if len(bad) > 40 else []), how, len(files)


def run_pytest():
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-rA", "--no-header", "-p", "no:cacheprovider"],
                          cwd=ROOT, capture_output=True, text=True)
    status = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"^(PASSED|FAILED|ERROR)\s+\S+::(\w+)", line)
        if m:
            status[m.group(2)] = m.group(1)
    tail = [l for l in proc.stdout.splitlines() if l.strip()][-1:] or [proc.stderr[-200:]]
    return proc.returncode, status, tail[0]


def main() -> int:
    ok_all = True
    print(f"repo: {ROOT}\n")

    bad = check_compile()
    print(f"[{'PASS' if not bad else 'FAIL'}] 1. every .py file compiles")
    for b in bad:
        print("       ", b)
    ok_all &= not bad

    bad, how, n = check_hygiene()
    print(f"[{'PASS' if not bad else 'FAIL'}] 2. repo hygiene ({n} files checked via {how})")
    for b in bad:
        print("       ", b)
    ok_all &= not bad

    code, status, tail = run_pytest()
    print(f"[{'PASS' if code == 0 else 'FAIL'}] 3. test suite: {tail}")
    ok_all &= code == 0

    print("[    ] 4. regression checklist")
    for label, names in CHECKLIST.items():
        states = [status.get(n, "NOT RUN") for n in names]
        good = all(s == "PASSED" for s in states)
        ok_all &= good
        detail = "" if good else "  <- " + ", ".join(f"{n}: {s}" for n, s in zip(names, states) if s != "PASSED")
        print(f"       [{'PASS' if good else 'FAIL'}] {label}{detail}")

    print("\n" + ("ALL CHECKS PASSED: safe to copy to the server." if ok_all else "NOT READY: fix the FAIL lines above."))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
