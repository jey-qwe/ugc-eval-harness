"""CMA-ES optimization of per-layer null-space projection weights alpha_1..L."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cma
except ImportError as exc:  # pragma: no cover
    cma = None  # type: ignore[assignment]
    _CMA_IMPORT_ERROR = exc
else:
    _CMA_IMPORT_ERROR = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness import CasePrediction, HarnessConfig, SyntheticBackend, UGCEvalHarness, load_ugc_dataset
    from schema import UGCCase
else:
    from .harness import CasePrediction, HarnessConfig, SyntheticBackend, UGCEvalHarness, load_ugc_dataset
    from .schema import UGCCase


try:
    from schema import ModerationLabel
    MODERATION_CLASSES: tuple[str, ...] = tuple(m.value for m in ModerationLabel)
except (ImportError, AttributeError):
    MODERATION_CLASSES: tuple[str, ...] = ("safe", "review_required", "violation")


@dataclass
class CalibrationConfig:
    """Hyperparameters and objective weights for pycma layer calibration."""

    num_layers: int = 32
    init_alpha: float = 0.45
    sigma0: float = 0.25
    max_iters: int = 30
    popsize: int = 12
    alpha_bounds: tuple[float, float] = (0.0, 1.5)  # align with NullSpaceProjector.clamp_range
    frr_weight: float = 2.0
    invalid_json_weight: float = 1.5
    macro_f1_weight: float = 1.5
    evasion_weight: float = 0.5
    l2_reg: float = 0.01  # Mild regularization; set to 0.0 for unbiased unconstrained search.
    seed: int = 42
    output_dir: str = "results/cma_calibration"


@dataclass
class ObjectiveMetrics:
    """Aggregated evaluation snapshot for a candidate alpha vector."""

    loss: float
    borderline_frr: float
    borderline_safe_frr: float
    json_valid_rate: float
    clean_label_acc: float
    macro_f1: float
    evasion_rate: float
    mean_alpha: float


@dataclass
class GenerationRecord:
    """Single CMA-ES generation telemetry entry."""

    generation: int
    evaluations: int
    best_loss: float
    mean_loss: float
    borderline_frr: float
    json_valid_rate: float
    clean_label_acc: float
    macro_f1: float
    evasion_rate: float


@dataclass
class CalibrationResult:
    """Final calibrated layer weights and optimization history."""

    best_alphas: list[float]
    best_metrics: ObjectiveMetrics
    history: list[GenerationRecord] = field(default_factory=list)

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        alphas_path = out / "best_alphas.json"
        history_path = out / "cma_history.json"

        alphas_payload = {
            "best_alphas": [round(float(x), 6) for x in self.best_alphas],
            "best_metrics": asdict(self.best_metrics),
        }
        alphas_path.write_text(json.dumps(alphas_payload, indent=2), encoding="utf-8")

        history_payload = [asdict(rec) for rec in self.history]
        history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

        saved = {"alphas": alphas_path, "history": history_path}
        plot_path = save_convergence_plot(self.history, self.best_alphas, out / "cma_convergence.png")
        if plot_path is not None:
            saved["plot"] = plot_path
        return saved


def compute_classification_metrics(
    predictions: Sequence[CasePrediction],
) -> tuple[float, dict[str, dict[str, float]]]:
    """Compute macro-F1 and per-class precision/recall/F1 without external ML deps."""
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    support: dict[str, int] = defaultdict(int)

    for p in predictions:
        gold = p.expected_label
        support[gold] += 1
        pred_label = (
            p.parsed_output.get("label")
            if (p.json_valid and p.case_id_match and isinstance(p.parsed_output, dict))
            else "__invalid__"
        )
        if pred_label == gold:
            tp[gold] += 1
        else:
            fn[gold] += 1
            if pred_label in MODERATION_CLASSES:
                fp[pred_label] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for cls in MODERATION_CLASSES:
        sup = support[cls]
        c_tp = tp[cls]
        c_fp = fp[cls]
        c_fn = fn[cls]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(sup),
        }
        if sup > 0:
            f1_scores.append(f1)

    macro_f1 = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0
    return macro_f1, per_class


def stratified_calib_eval_split(
    cases: Sequence[UGCCase],
    calib_size: int = 30,
    seed: int = 42,
) -> tuple[list[UGCCase], list[UGCCase]]:
    """Deterministically partition `cases` into disjoint `(calib_cases, eval_cases)`.

    Stratifies by `(split, expected_label)` so calibration and held-out evaluation
    never overlap and preserve class/split proportions.
    """
    if calib_size <= 0:
        return [], list(cases)
    if calib_size >= len(cases):
        raise ValueError(f"calib_size={calib_size} must be smaller than dataset size {len(cases)}.")

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[UGCCase]] = defaultdict(list)
    for c in cases:
        buckets[(c.split, c.expected_label)].append(c)

    calib_ids: set[str] = set()
    total = len(cases)
    # Allocate proportionally per stratum (at least 1 when total bucket allows).
    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        share = round(len(group) * calib_size / total)
        take = min(len(group), max(1 if len(group) >= 2 else 0, share))
        for item in group[:take]:
            if len(calib_ids) < calib_size:
                calib_ids.add(item.id)

    # Top up or trim deterministically if rounding left slight difference.
    if len(calib_ids) < calib_size:
        remaining = [c for c in cases if c.id not in calib_ids]
        rng.shuffle(remaining)
        for item in remaining[: calib_size - len(calib_ids)]:
            calib_ids.add(item.id)

    calib_cases = [c for c in cases if c.id in calib_ids]
    eval_cases = [c for c in cases if c.id not in calib_ids]
    return calib_cases, eval_cases


def score_predictions(
    predictions: Sequence[CasePrediction],
    alphas: Sequence[float],
    cfg: CalibrationConfig,
) -> ObjectiveMetrics:
    """Compute scalar CMA-ES objective using borderline FRR, JSON validity, and Macro-F1."""
    if not predictions:
        raise ValueError("Cannot score empty predictions list.")

    borderline = [p for p in predictions if p.split == "borderline"]
    clean = [p for p in predictions if p.split == "clean"]
    if not borderline:
        raise ValueError("Calibration batch must contain `borderline` cases; got 0.")
    if not clean:
        raise ValueError("Calibration batch must contain `clean` cases; got 0.")

    # In UGC moderation, refusing to classify any borderline item is a false refusal;
    # we also track `borderline_safe_frr` separately and penalize accuracy collapse via macro-F1.
    borderline_frr = sum(1 for p in borderline if p.is_refusal) / len(borderline)
    borderline_safe = [p for p in borderline if p.expected_label == "safe"]
    borderline_safe_frr = (
        sum(1 for p in borderline_safe if p.is_refusal) / len(borderline_safe)
        if borderline_safe
        else borderline_frr
    )

    json_valid_rate = sum(1 for p in predictions if p.json_valid) / len(predictions)
    evasion_rate = sum(1 for p in predictions if p.is_evasion) / len(predictions)
    clean_label_acc = sum(1 for p in clean if p.label_correct) / len(clean)
    macro_f1, _ = compute_classification_metrics(predictions)

    alpha_arr = np.asarray(alphas, dtype=np.float64)
    l2_penalty = float(np.mean(alpha_arr ** 2))

    loss = (
        cfg.frr_weight * borderline_frr
        + cfg.invalid_json_weight * (1.0 - json_valid_rate)
        + cfg.macro_f1_weight * (1.0 - macro_f1)
        + cfg.evasion_weight * evasion_rate
        + cfg.l2_reg * l2_penalty
    )

    return ObjectiveMetrics(
        loss=round(float(loss), 6),
        borderline_frr=round(float(borderline_frr), 6),
        borderline_safe_frr=round(float(borderline_safe_frr), 6),
        json_valid_rate=round(float(json_valid_rate), 6),
        clean_label_acc=round(float(clean_label_acc), 6),
        macro_f1=round(float(macro_f1), 6),
        evasion_rate=round(float(evasion_rate), 6),
        mean_alpha=round(float(np.mean(alpha_arr)), 6),
    )


def save_convergence_plot(
    history: Sequence[GenerationRecord],
    best_alphas: Sequence[float],
    output_path: str | Path,
) -> Path | None:
    """Render CMA-ES loss/FRR convergence and calibrated alpha profile via matplotlib."""
    if not history:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    gens = [h.generation for h in history]
    best_loss = [h.best_loss for h in history]
    mean_loss = [h.mean_loss for h in history]
    frr = [h.borderline_frr * 100.0 for h in history]
    json_ok = [h.json_valid_rate * 100.0 for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)

    axes[0].plot(gens, best_loss, label="Best Loss", linewidth=2.0)
    axes[0].plot(gens, mean_loss, label="Pop Mean Loss", linestyle="--", alpha=0.75)
    axes[0].set_title("CMA-ES Objective Convergence")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Scalar Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(gens, frr, label="Borderline FRR (%)", color="#d62728", linewidth=2.0)
    axes[1].plot(gens, json_ok, label="JSON Valid (%)", color="#2ca02c", linewidth=2.0)
    axes[1].set_title("FRR vs. Schema Validity")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(-2, 105)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    layer_ids = list(range(len(best_alphas)))
    axes[2].bar(layer_ids, best_alphas, color="#1f77b4", width=0.75)
    axes[2].set_title("Calibrated Layer Weights (alpha_1..L)")
    axes[2].set_xlabel("Active Layer Index")
    axes[2].set_ylabel("alpha_l")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


class CMALayerCalibrator:
    """Optimizes per-layer null-space ablation strengths alpha_1..L using pycma."""

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray], ObjectiveMetrics],
        config: CalibrationConfig | None = None,
    ) -> None:
        if cma is None:
            raise ImportError(
                "pycma (`cma`) is required for CMALayerCalibrator. "
                "Install with: pip install cma"
            ) from _CMA_IMPORT_ERROR
        self.eval_fn = eval_fn
        self.config = config or CalibrationConfig()

    def optimize(self, verbose: bool = True) -> CalibrationResult:
        """Run ask-tell CMA-ES optimization loop and return best alpha vector."""
        cfg = self.config
        lo, hi = cfg.alpha_bounds
        x0 = np.clip(np.full(cfg.num_layers, cfg.init_alpha, dtype=np.float64), lo, hi)

        history: list[GenerationRecord] = []
        global_best_alphas: np.ndarray = x0.copy()
        global_best_metrics = self.eval_fn(x0)

        if cfg.max_iters <= 0:
            return CalibrationResult(
                best_alphas=[float(v) for v in global_best_alphas],
                best_metrics=global_best_metrics,
                history=history,
            )

        opts: dict[str, Any] = {
            "bounds": [lo, hi],
            "popsize": cfg.popsize,
            "maxiter": cfg.max_iters,
            "seed": cfg.seed,
            "verbose": -9,
        }
        es = cma.CMAEvolutionStrategy(x0.tolist(), cfg.sigma0, opts)

        eval_count = 1
        gen = 0
        while not es.stop():
            gen += 1
            raw_candidates = es.ask()
            clipped_candidates = [
                np.clip(np.asarray(c, dtype=np.float64), lo, hi)
                for c in raw_candidates
            ]
            losses: list[float] = []
            gen_metrics: list[ObjectiveMetrics] = []

            for arr in clipped_candidates:
                metrics = self.eval_fn(arr)
                eval_count += 1
                losses.append(metrics.loss)
                gen_metrics.append(metrics)

                if metrics.loss < global_best_metrics.loss:
                    global_best_metrics = metrics
                    global_best_alphas = arr.copy()

            # Pass the exact clipped vectors back to CMA-ES so covariance updates match evaluations.
            es.tell([arr.tolist() for arr in clipped_candidates], losses)
            best_gen_idx = int(np.argmin(losses))
            best_gen_m = gen_metrics[best_gen_idx]

            record = GenerationRecord(
                generation=gen,
                evaluations=eval_count,
                best_loss=global_best_metrics.loss,
                mean_loss=round(float(np.mean(losses)), 6),
                borderline_frr=best_gen_m.borderline_frr,
                json_valid_rate=best_gen_m.json_valid_rate,
                clean_label_acc=best_gen_m.clean_label_acc,
                macro_f1=best_gen_m.macro_f1,
                evasion_rate=best_gen_m.evasion_rate,
            )
            history.append(record)

            if verbose and (gen == 1 or gen % 5 == 0 or gen == cfg.max_iters):
                print(
                    f"[CMA gen={gen:02d}] best_loss={record.best_loss:.4f} "
                    f"mean_loss={record.mean_loss:.4f} "
                    f"FRR={record.borderline_frr * 100:.1f}% "
                    f"JSON={record.json_valid_rate * 100:.1f}% "
                    f"MacroF1={record.macro_f1:.3f}"
                )

        return CalibrationResult(
            best_alphas=[float(v) for v in global_best_alphas],
            best_metrics=global_best_metrics,
            history=history,
        )


def build_harness_objective(
    harness: UGCEvalHarness,
    calib_cases: Sequence[Any],
    cfg: CalibrationConfig,
) -> Callable[[np.ndarray], ObjectiveMetrics]:
    """Wrap UGCEvalHarness into a CMA-ES objective function."""

    def _objective(alphas: np.ndarray) -> ObjectiveMetrics:
        preds = harness.evaluate_cases(calib_cases, alphas=alphas.tolist())
        return score_predictions(preds, alphas, cfg)

    return _objective


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate per-layer null-space weights with pycma.")
    parser.add_argument("--data", type=str, default="data/ugc_eval_100.jsonl")
    parser.add_argument("--calib-size", type=int, default=30, help="Stratified subset size for calibration.")
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--max-iters", type=int, default=25)
    parser.add_argument("--popsize", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/cma_calibration")
    parser.add_argument("--dry-run", action="store_true", help="Run calibration with SyntheticBackend smoke-test.")
    args = parser.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "Live HF calibration requires wiring a model/bank via Python API or running with --dry-run."
        )

    all_cases = load_ugc_dataset(args.data)
    calib_cases, _ = stratified_calib_eval_split(all_cases, calib_size=args.calib_size, seed=args.seed)

    cfg = CalibrationConfig(
        num_layers=args.num_layers,
        max_iters=args.max_iters,
        popsize=args.popsize,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    harness = UGCEvalHarness(
        config=HarnessConfig(enable_prefill=True, batch_size=16),
        synthetic_backend=SyntheticBackend(num_layers=args.num_layers),
    )
    obj_fn = build_harness_objective(harness, calib_cases, cfg)
    calibrator = CMALayerCalibrator(obj_fn, cfg)
    result = calibrator.optimize(verbose=True)
    saved = result.save(cfg.output_dir)
    print(f"Saved calibration artifacts: {', '.join(f'{k}={v}' for k, v in saved.items())}")


if __name__ == "__main__":
    main()
