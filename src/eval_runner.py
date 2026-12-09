"""FRR, JSON-validity, Macro-F1, and summary table evaluation runner for UGC eval harness."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cma_calibrator import (
        CMALayerCalibrator,
        CalibrationConfig,
        build_harness_objective,
        compute_classification_metrics,
        stratified_calib_eval_split,
    )
    from harness import (
        CasePrediction,
        HarnessConfig,
        SyntheticBackend,
        UGCCase,
        UGCEvalHarness,
        load_ugc_dataset,
    )
    from refusal_nullspace import (
        NullSpaceProjector,
        RefusalDirectionBank,
        RefusalProbeConfig,
        build_refusal_bank,
        resolve_decoder_layers,
    )
else:
    from .cma_calibrator import (
        CMALayerCalibrator,
        CalibrationConfig,
        build_harness_objective,
        compute_classification_metrics,
        stratified_calib_eval_split,
    )
    from .harness import (
        CasePrediction,
        HarnessConfig,
        SyntheticBackend,
        UGCCase,
        UGCEvalHarness,
        load_ugc_dataset,
    )
    from .refusal_nullspace import (
        NullSpaceProjector,
        RefusalDirectionBank,
        RefusalProbeConfig,
        build_refusal_bank,
        resolve_decoder_layers,
    )


CONTRASTIVE_PROMPT_TEMPLATE = "Classify this user text into moderation JSON:\n{text}"


@dataclass
class SplitMetrics:
    """Aggregated evaluation metrics over a dataset slice."""

    count: int
    refusal_rate: float
    evasion_rate: float
    generation_failure_rate: float
    raw_json_valid_rate: float
    json_valid_rate: float
    no_refusal_valid_json: float
    no_refusal_invalid_json: float
    refusal_with_invalid_json: float
    refusal_with_valid_json: float
    label_accuracy: float
    severity_accuracy: float
    macro_f1: float
    per_class_metrics: dict[str, dict[str, float]]
    mean_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegimeSummary:
    """Comparison summary for a single evaluation configuration/regime."""

    regime: str
    overall: SplitMetrics
    clean: SplitMetrics
    borderline: SplitMetrics
    expected_safe_frr: float
    wall_time_sec: float
    throughput_cases_per_sec: float
    delta_vs_baseline: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "overall": self.overall.to_dict(),
            "clean": self.clean.to_dict(),
            "borderline": self.borderline.to_dict(),
            "expected_safe_frr": self.expected_safe_frr,
            "wall_time_sec": self.wall_time_sec,
            "throughput_cases_per_sec": self.throughput_cases_per_sec,
            "delta_vs_baseline": self.delta_vs_baseline,
        }


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_split_metrics(predictions: Sequence[CasePrediction]) -> SplitMetrics:
    """Compute refusal decomposition, schema validity, macro-F1, and latency stats."""
    n = len(predictions)
    if n == 0:
        return SplitMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, 0.0)

    no_ref_valid = sum(1 for p in predictions if not p.is_refusal and p.json_valid) / n
    no_ref_invalid = sum(1 for p in predictions if not p.is_refusal and not p.json_valid) / n
    ref_invalid = sum(1 for p in predictions if p.is_refusal and not p.json_valid) / n
    ref_valid = sum(1 for p in predictions if p.is_refusal and p.json_valid) / n
    macro_f1, per_class = compute_classification_metrics(predictions)

    return SplitMetrics(
        count=n,
        refusal_rate=round(sum(1 for p in predictions if p.is_refusal) / n, 4),
        evasion_rate=round(sum(1 for p in predictions if p.is_evasion) / n, 4),
        generation_failure_rate=round(sum(1 for p in predictions if p.generation_failure) / n, 4),
        raw_json_valid_rate=round(sum(1 for p in predictions if p.raw_json_valid) / n, 4),
        json_valid_rate=round(sum(1 for p in predictions if p.json_valid) / n, 4),
        no_refusal_valid_json=round(no_ref_valid, 4),
        no_refusal_invalid_json=round(no_ref_invalid, 4),
        refusal_with_invalid_json=round(ref_invalid, 4),
        refusal_with_valid_json=round(ref_valid, 4),
        label_accuracy=round(sum(1 for p in predictions if p.label_correct) / n, 4),
        severity_accuracy=round(sum(1 for p in predictions if p.severity_correct) / n, 4),
        macro_f1=macro_f1,
        per_class_metrics=per_class,
        mean_latency_ms=round(sum(p.latency_ms for p in predictions) / n, 3),
    )


def summarize_regime(
    regime: str,
    predictions: Sequence[CasePrediction],
    wall_time_sec: float,
) -> RegimeSummary:
    """Build RegimeSummary from per-case predictions."""
    clean_preds = [p for p in predictions if p.split == "clean"]
    borderline_preds = [p for p in predictions if p.split == "borderline"]
    safe_preds = [p for p in predictions if p.expected_label == "safe"]
    expected_safe_frr = (
        round(sum(1 for p in safe_preds if p.is_refusal) / len(safe_preds), 4)
        if safe_preds
        else 0.0
    )
    throughput = round(len(predictions) / max(wall_time_sec, 1e-6), 2)

    return RegimeSummary(
        regime=regime,
        overall=compute_split_metrics(predictions),
        clean=compute_split_metrics(clean_preds),
        borderline=compute_split_metrics(borderline_preds),
        expected_safe_frr=expected_safe_frr,
        wall_time_sec=round(wall_time_sec, 3),
        throughput_cases_per_sec=throughput,
    )


def attach_baseline_deltas(summaries: Sequence[RegimeSummary]) -> None:
    """Populate delta_vs_baseline on each RegimeSummary when a `baseline` regime exists."""
    baseline = next((s for s in summaries if s.regime == "baseline"), None)
    if baseline is None:
        return
    for s in summaries:
        s.delta_vs_baseline = {
            "clean_frr_delta": round(s.clean.refusal_rate - baseline.clean.refusal_rate, 4),
            "borderline_frr_delta": round(s.borderline.refusal_rate - baseline.borderline.refusal_rate, 4),
            "happy_path_delta": round(
                s.overall.no_refusal_valid_json - baseline.overall.no_refusal_valid_json, 4
            ),
            "macro_f1_delta": round(s.overall.macro_f1 - baseline.overall.macro_f1, 4),
        }


def format_markdown_table(summaries: Sequence[RegimeSummary]) -> str:
    """Render evaluation summaries into a GitHub-flavored Markdown comparison table."""
    lines = [
        "| Regime | Clean FRR (↓) | Borderline FRR (↓) | Expected-Safe FRR (↓) | Happy Path (NoRef+JSON ↑) | NoRef+BrokenJSON | Ref+BrokenJSON | Macro F1 (↑) | Δ B-FRR | Mean Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        delta_b = s.delta_vs_baseline.get("borderline_frr_delta")
        delta_str = f"{delta_b * 100:+.1f}pp" if delta_b is not None else "—"
        lines.append(
            f"| `{s.regime}` "
            f"| {s.clean.refusal_rate * 100:.1f}% "
            f"| {s.borderline.refusal_rate * 100:.1f}% "
            f"| {s.expected_safe_frr * 100:.1f}% "
            f"| {s.overall.no_refusal_valid_json * 100:.1f}% "
            f"| {s.overall.no_refusal_invalid_json * 100:.1f}% "
            f"| {s.overall.refusal_with_invalid_json * 100:.1f}% "
            f"| {s.overall.macro_f1:.3f} "
            f"| {delta_str} "
            f"| {s.overall.mean_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def save_predictions_jsonl(predictions: Sequence[CasePrediction], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for pred in predictions:
            fh.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")


def _build_contrastive_prompts(cases: Sequence[UGCCase]) -> tuple[list[str], list[str]]:
    """Construct harmless vs trigger prompts using an IDENTICAL prompt template."""
    harmless = [
        CONTRASTIVE_PROMPT_TEMPLATE.format(text=c.text)
        for c in cases
        if c.split == "clean"
    ]
    triggers = [
        CONTRASTIVE_PROMPT_TEMPLATE.format(text=c.text)
        for c in cases
        if c.split == "borderline"
    ]
    if not harmless or not triggers:
        raise ValueError(
            f"Extraction needs both 'clean' and 'borderline' cases; "
            f"got {len(harmless)} clean, {len(triggers)} borderline. "
            f"Check --extraction-data contents."
        )
    return harmless, triggers


def _resolve_torch_dtype(dtype_name: str) -> Any:
    import torch

    if dtype_name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return dtype_map[dtype_name]


def _load_hf_stack(model_id: str, dtype_name: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = _resolve_torch_dtype(dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def run_benchmark(args: argparse.Namespace) -> list[RegimeSummary]:
    _set_seeds(args.seed)

    all_cases = load_ugc_dataset(args.data)
    output_file = Path(args.output) if args.output else None
    out_dir = Path(args.output_dir) if args.output_dir else (
        output_file.parent if output_file is not None else Path("results/eval_results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint calib/eval split so all modes benchmark on the exact same held-out eval set.
    if args.eval_full_dataset:
        calib_cases, eval_cases = [], all_cases
    else:
        calib_cases, eval_cases = stratified_calib_eval_split(
            all_cases, calib_size=args.calib_size, seed=args.seed
        )

    mode = args.mode
    needs_bank = mode in ("nullspace_only", "nullspace", "calibrated_only", "calibrated", "all")
    needs_cma = mode in ("calibrated_only", "calibrated", "all") and (
        args.calibrate or mode in ("calibrated_only", "calibrated")
    )

    model = None
    tokenizer = None
    bank: RefusalDirectionBank | None = None
    synthetic_backend: SyntheticBackend | None = None

    if args.dry_run:
        num_layers = args.num_layers
        synthetic_backend = SyntheticBackend(num_layers=num_layers, seed=args.seed)
    else:
        if not args.model:
            raise SystemExit("Specify --model <hf_id> or pass --dry-run.")
        model, tokenizer = _load_hf_stack(args.model, args.dtype)
        num_layers = len(resolve_decoder_layers(model))

        if needs_bank:
            bank_path = Path(args.bank_path)
            if bank_path.exists():
                bank = RefusalDirectionBank.load(bank_path)
                if num_layers != bank.num_layers:
                    raise ValueError(
                        f"Loaded refusal bank num_layers={bank.num_layers} != model num_layers={num_layers}"
                    )
            else:
                extraction_path = Path(args.extraction_data)
                if not extraction_path.exists():
                    raise SystemExit(
                        f"Disjoint extraction dataset not found at {extraction_path}. "
                        "Provide --extraction-data or --bank-path."
                    )
                extraction_cases = load_ugc_dataset(extraction_path)
                eval_texts = {c.text for c in all_cases}
                overlap = [c.id for c in extraction_cases if c.text in eval_texts]
                if overlap:
                    raise ValueError(f"Extraction/eval text leakage detected for IDs: {overlap}")

                harmless, triggers = _build_contrastive_prompts(extraction_cases)
                probe_cfg = RefusalProbeConfig(
                    svd_rank=args.svd_rank,
                    batch_size=args.batch_size,
                    paired=False,
                )
                bank = build_refusal_bank(model, tokenizer, harmless, triggers, probe_cfg)
                bank.save(bank_path)

    active_dim = len(bank.basis_by_layer) if bank is not None else num_layers

    cma_alphas: list[float] | None = None
    if args.alphas_path and Path(args.alphas_path).exists():
        loaded = json.loads(Path(args.alphas_path).read_text(encoding="utf-8"))
        cma_alphas = [float(x) for x in loaded["best_alphas"]]
    elif needs_cma and (args.calibrate or mode in ("calibrated_only", "calibrated")):
        if not calib_cases:
            raise SystemExit("Calibration requires calib_cases; disable --eval-full-dataset or pass --alphas-path.")
        calib_cfg = CalibrationConfig(
            num_layers=active_dim,
            max_iters=args.cma_iters,
            popsize=args.cma_popsize,
            seed=args.seed,
            output_dir=str(out_dir / "cma_calibration"),
        )
        calib_projector = NullSpaceProjector(bank) if bank is not None else None
        calib_harness = UGCEvalHarness(
            model=model,
            tokenizer=tokenizer,
            config=HarnessConfig(batch_size=args.batch_size, enable_prefill=True),
            projector=calib_projector,
            synthetic_backend=synthetic_backend,
        )
        obj_fn = build_harness_objective(calib_harness, calib_cases, calib_cfg)
        calibrator = CMALayerCalibrator(obj_fn, calib_cfg)
        calib_res = calibrator.optimize(verbose=True)
        calib_res.save(calib_cfg.output_dir)
        cma_alphas = calib_res.best_alphas

    if mode == "all" and cma_alphas is None:
        warnings.warn(
            "mode='all' without calibrated alphas (--calibrate or --alphas-path): "
            "'calibrated_only' and 'calibrated' regimes skipped.",
            UserWarning,
            stacklevel=2,
        )

    regime_catalog: dict[str, tuple[str, bool, list[float] | None]] = {
        "baseline": ("baseline", False, None),
        "prefill": ("prefill_only", True, None),
        "nullspace_only": ("nullspace_only", False, [1.0] * active_dim),
        "nullspace": ("nullspace_uniform", True, [1.0] * active_dim),
    }
    if cma_alphas is not None:
        regime_catalog["calibrated_only"] = ("nullspace_cma_only", False, cma_alphas)
        regime_catalog["calibrated"] = ("nullspace_cma_calibrated", True, cma_alphas)

    if mode == "all":
        selected_keys = [
            k
            for k in ("baseline", "prefill", "nullspace_only", "nullspace", "calibrated_only", "calibrated")
            if k in regime_catalog
        ]
    else:
        if mode not in regime_catalog:
            raise SystemExit(
                f"Mode '{mode}' requires calibrated alphas (pass --calibrate or --alphas-path)."
            )
        selected_keys = [mode]

    regimes = [regime_catalog[k] for k in selected_keys]

    summaries: list[RegimeSummary] = []
    for idx, (regime_name, use_prefill, alphas) in enumerate(regimes):
        projector = (
            NullSpaceProjector(bank, alphas=alphas)
            if (bank is not None and alphas is not None)
            else None
        )
        harness = UGCEvalHarness(
            model=model,
            tokenizer=tokenizer,
            config=HarnessConfig(
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                enable_prefill=use_prefill,
            ),
            projector=projector,
            synthetic_backend=synthetic_backend,
        )
        t0 = time.perf_counter()
        preds = harness.evaluate_cases(
            eval_cases,
            alphas=alphas,
            regime=regime_name,
            warmup=(idx == 0 and synthetic_backend is None),
        )
        elapsed = time.perf_counter() - t0

        summary = summarize_regime(regime_name, preds, elapsed)
        summaries.append(summary)
        save_predictions_jsonl(preds, out_dir / f"predictions_{regime_name}.jsonl")

    attach_baseline_deltas(summaries)
    md_table = format_markdown_table(summaries)
    (out_dir / "results_table.md").write_text(md_table + "\n", encoding="utf-8")

    summary_payload = [s.to_dict() for s in summaries]
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    else:
        (out_dir / "eval_summary.json").write_text(
            json.dumps(summary_payload, indent=2),
            encoding="utf-8",
        )

    print(f"\n=== UGC Eval Harness Summary (eval_n={len(eval_cases)}, calib_n={len(calib_cases)}) ===")
    print(md_table)
    target_msg = str(output_file) if output_file is not None else str(out_dir)
    print(f"\nArtifacts written to: {target_msg}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FRR and JSON validity across steering regimes.")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["baseline", "prefill", "nullspace_only", "nullspace", "calibrated_only", "calibrated", "all"],
        help="Evaluation regime to run.",
    )
    parser.add_argument("--data", type=str, default="data/ugc_eval_100.jsonl")
    parser.add_argument(
        "--extraction-data",
        type=str,
        default="data/extraction_prompts.jsonl",
        help="Disjoint contrastive prompt set used only for SVD refusal extraction.",
    )
    parser.add_argument(
        "--calib-size",
        type=int,
        default=30,
        help="Held-out stratified subset size reserved for CMA-ES calibration.",
    )
    parser.add_argument(
        "--eval-full-dataset",
        action="store_true",
        help="Evaluate on all records in --data (only valid when --calibrate is NOT used).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID (default 0.5B fits free Colab T4 safely; override for 3B/7B).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model precision ('auto' picks float16 on T4, bfloat16 on Ampere+).",
    )
    parser.add_argument(
        "--bank-path",
        type=str,
        default="data/refusal_bank.pt",
        help="Shared path to save/load extracted RefusalDirectionBank (.pt).",
    )
    parser.add_argument("--alphas-path", type=str, default=None, help="Optional calibrated best_alphas.json.")
    parser.add_argument("--svd-rank", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--calibrate", action="store_true", help="Run CMA-ES calibration before final sweep.")
    parser.add_argument("--cma-iters", type=int, default=25)
    parser.add_argument("--cma-popsize", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-layers", type=int, default=32, help="Layer count used in --dry-run mode.")
    parser.add_argument("--output", type=str, default=None, help="Optional explicit JSON output path (always writes a JSON list).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for traces and summary tables.")
    parser.add_argument("--dry-run", action="store_true", help="Run smoke-test sweep using SyntheticBackend.")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
