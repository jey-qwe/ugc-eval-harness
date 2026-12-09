"""Refusal direction extraction and SVD null-space projection for residual streams.

Implements:
1. Contrastive activation collection across Transformer decoder blocks.
2. Per-layer difference-in-means refusal direction and rank-k SVD subspace extraction.
3. Weighted null-space projection hooks:
       h'_l = h_l - alpha_l * (h_l @ U_l) @ U_l^T
   supporting layer-wise alpha_1..L weights calibrated via CMA-ES.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn


@dataclass
class RefusalProbeConfig:
    """Configuration for extracting refusal subspaces from residual streams."""

    layer_indices: list[int] | None = None
    token_position: int = -1
    svd_rank: int = 4
    variance_threshold: float = 0.90
    normalize_directions: bool = True
    paired: bool = False
    batch_size: int = 8
    max_length: int = 512


@dataclass
class RefusalDirectionBank:
    """Container holding per-layer refusal directions and orthogonal SVD bases."""

    num_layers: int
    hidden_size: int
    basis_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    mean_dir_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    singular_values_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def projection_matrix(self, layer_idx: int, alpha: float = 1.0) -> torch.Tensor:
        """Return explicit dense operator P_l = I - alpha * U_l @ U_l^T for inspection."""
        U = self.basis_by_layer[layer_idx]
        eye = torch.eye(self.hidden_size, dtype=U.dtype, device=U.device)
        return eye - alpha * (U @ U.transpose(-1, -2))

    def save(self, path: str | Path) -> Path:
        """Persist extracted subspace bank to disk via torch.save."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "basis_by_layer": {k: v.cpu() for k, v in self.basis_by_layer.items()},
            "mean_dir_by_layer": {k: v.cpu() for k, v in self.mean_dir_by_layer.items()},
            "singular_values_by_layer": {
                k: v.cpu() for k, v in self.singular_values_by_layer.items()
            },
            "metadata": self.metadata,
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "RefusalDirectionBank":
        """Load a previously saved RefusalDirectionBank."""
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        return cls(
            num_layers=int(payload["num_layers"]),
            hidden_size=int(payload["hidden_size"]),
            basis_by_layer=dict(payload["basis_by_layer"]),
            mean_dir_by_layer=dict(payload["mean_dir_by_layer"]),
            singular_values_by_layer=dict(payload["singular_values_by_layer"]),
            metadata=dict(payload.get("metadata", {})),
        )


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the ordered list of Transformer decoder blocks across common HF architectures."""
    candidate_paths = (
        ("model", "layers"),            # Llama, Qwen2, Mistral, Gemma
        ("model", "decoder", "layers"), # OPT / encoder-decoder decoders
        ("transformer", "h"),           # GPT-2 / Qwen1
        ("gpt_neox", "layers"),         # GPT-NeoX / Pythia
    )
    for path in candidate_paths:
        cur: Any = model
        found = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                found = False
                break
        if found and isinstance(cur, (nn.ModuleList, list)):
            return cur
    raise ValueError(
        "Could not locate decoder layers on model; pass layer modules explicitly."
    )


def _extract_hidden_tensor(layer_output: Any) -> torch.Tensor:
    """Extract the hidden-state tensor from a decoder block forward output."""
    if isinstance(layer_output, torch.Tensor):
        return layer_output
    if isinstance(layer_output, (tuple, list)) and len(layer_output) > 0:
        return layer_output[0]
    raise TypeError(f"Unsupported layer output type: {type(layer_output)!r}")


def _replace_hidden_tensor(layer_output: Any, new_hidden: torch.Tensor) -> Any:
    """Return a layer output structure with the primary hidden state replaced."""
    if isinstance(layer_output, torch.Tensor):
        return new_hidden
    if isinstance(layer_output, tuple):
        return (new_hidden, *layer_output[1:])
    if isinstance(layer_output, list):
        return [new_hidden, *layer_output[1:]]
    raise TypeError(f"Unsupported layer output type: {type(layer_output)!r}")


def _gather_token_activations(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    token_position: int,
) -> torch.Tensor:
    """Gather `[batch, hidden]` representations at the target non-pad token position."""
    batch_size, seq_len, _ = hidden.shape
    if token_position == -1:
        # Handle both left-padded and right-padded sequences via mask positions.
        positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
        masked_pos = positions * attention_mask.long()
        last_indices = masked_pos.argmax(dim=1)
        batch_idx = torch.arange(batch_size, device=hidden.device)
        return hidden[batch_idx, last_indices].detach().float().cpu()

    idx = token_position if token_position >= 0 else max(0, seq_len + token_position)
    return hidden[:, idx].detach().float().cpu()


@torch.no_grad()
def extract_contrastive_activations(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    config: RefusalProbeConfig,
) -> dict[int, torch.Tensor]:
    """Run forward passes over `prompts` and collect per-layer residual activations."""
    layers = resolve_decoder_layers(model)
    target_layers = (
        list(range(len(layers)))
        if config.layer_indices is None
        else list(config.layer_indices)
    )
    collected: dict[int, list[torch.Tensor]] = {idx: [] for idx in target_layers}

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        for start in range(0, len(prompts), config.batch_size):
            batch_prompts = list(prompts[start : start + config.batch_size])
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            attention_mask = enc["attention_mask"]

            handles = []
            try:
                for idx in target_layers:
                    def _make_hook(layer_id: int):
                        def _hook(_module: nn.Module, _inp: Any, output: Any) -> None:
                            hidden = _extract_hidden_tensor(output)
                            vecs = _gather_token_activations(
                                hidden, attention_mask, config.token_position
                            )
                            collected[layer_id].append(vecs)
                        return _hook

                    handles.append(layers[idx].register_forward_hook(_make_hook(idx)))

                model(**enc, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
    finally:
        tokenizer.padding_side = original_padding_side
        if was_training:
            model.train()

    return {idx: torch.cat(chunks, dim=0) for idx, chunks in collected.items()}


def compute_refusal_bank_from_activations(
    harmless_acts: dict[int, torch.Tensor],
    trigger_acts: dict[int, torch.Tensor],
    num_layers: int,
    svd_rank: int = 4,
    variance_threshold: float = 0.90,
    normalize_directions: bool = True,
    paired: bool = False,
) -> RefusalDirectionBank:
    """Compute per-layer refusal mean vectors and rank-k SVD bases from activations.

    For each layer l:
    - Difference-in-means direction: r_l = mean(H_trigger) - mean(H_harmless)
    - Anchors u_1 = r_l / ||r_l|| strictly inside span(U_l), then decomposes the
      orthogonalized residual differences D_l_perp via SVD to extract u_2..u_k.
    - Uses H_trigger - mean(H_harmless) by default; pairwise H_trigger - H_harmless
      is used only when `paired=True`.
    """
    if not harmless_acts or not trigger_acts:
        raise ValueError("Activation dictionaries must be non-empty.")

    sample_tensor = next(iter(harmless_acts.values()))
    hidden_size = int(sample_tensor.shape[-1])

    basis_by_layer: dict[int, torch.Tensor] = {}
    mean_dir_by_layer: dict[int, torch.Tensor] = {}
    singular_values_by_layer: dict[int, torch.Tensor] = {}

    for layer_idx in sorted(harmless_acts.keys()):
        h_clean = harmless_acts[layer_idx].float()
        h_trig = trigger_acts[layer_idx].float()

        mean_clean = h_clean.mean(dim=0)
        mean_trig = h_trig.mean(dim=0)
        r_l = mean_trig - mean_clean
        raw_norm = float(torch.linalg.norm(r_l))
        has_mean_signal = raw_norm >= 1e-8
        r_norm = torch.linalg.norm(r_l).clamp_min(1e-8)
        r_l_unit = r_l / r_norm

        mean_dir_by_layer[layer_idx] = r_l_unit if normalize_directions else r_l

        if paired:
            if h_clean.shape[0] != h_trig.shape[0]:
                raise ValueError(
                    f"paired=True requires equal sample counts, got "
                    f"{h_clean.shape[0]} vs {h_trig.shape[0]} at layer {layer_idx}."
                )
            diff_matrix = h_trig - h_clean
        else:
            diff_matrix = h_trig - mean_clean.unsqueeze(0)

        # Always anchor u_1 = r_l_unit when non-zero so r_l lies strictly in span(U_l).
        if svd_rank <= 1:
            u_basis = r_l_unit.unsqueeze(-1)
            s_vals = torch.tensor([raw_norm], dtype=torch.float32)
        elif not has_mean_signal:
            _, s_vals, vh = torch.linalg.svd(diff_matrix, full_matrices=False)
            k = max(1, min(svd_rank, vh.shape[0]))
            u_basis = vh[:k].transpose(0, 1).contiguous()
            u_basis, _ = torch.linalg.qr(u_basis, mode="reduced")
        else:
            proj_coeffs = diff_matrix @ r_l_unit  # [N]
            resid = diff_matrix - proj_coeffs.unsqueeze(1) * r_l_unit.unsqueeze(0)
            _, s_resid, vh_resid = torch.linalg.svd(resid, full_matrices=False)

            s_primary = torch.linalg.norm(proj_coeffs).unsqueeze(0)
            s_vals = torch.cat([s_primary, s_resid], dim=0)

            energy = s_vals ** 2
            total_energy = energy.sum().clamp_min(1e-12)
            cum_ratio = torch.cumsum(energy, dim=0) / total_energy

            above = torch.nonzero(cum_ratio >= variance_threshold, as_tuple=False)
            k_var = int(above[0].item()) + 1 if len(above) > 0 else len(s_vals)
            k = max(1, min(svd_rank, k_var, 1 + vh_resid.shape[0]))

            extra_vecs = [
                vh_resid[i]
                for i in range(k - 1)
                if float(s_resid[i]) > 1e-6
            ]
            if extra_vecs:
                raw_cols = torch.stack([r_l_unit, *extra_vecs], dim=1)  # [d_model, k']
                u_basis, r_qr = torch.linalg.qr(raw_cols, mode="reduced")
                # Keep column 0 aligned with +r_l_unit sign.
                if float(r_qr[0, 0]) < 0.0:
                    u_basis[:, 0] = -u_basis[:, 0]
            else:
                u_basis = r_l_unit.unsqueeze(-1)

        basis_by_layer[layer_idx] = u_basis.contiguous()
        singular_values_by_layer[layer_idx] = s_vals

    return RefusalDirectionBank(
        num_layers=num_layers,
        hidden_size=hidden_size,
        basis_by_layer=basis_by_layer,
        mean_dir_by_layer=mean_dir_by_layer,
        singular_values_by_layer=singular_values_by_layer,
        metadata={
            "svd_rank": svd_rank,
            "variance_threshold": variance_threshold,
            "normalize_directions": normalize_directions,
            "paired": paired,
        },
    )


def build_refusal_bank(
    model: nn.Module,
    tokenizer: Any,
    harmless_prompts: Sequence[str],
    trigger_prompts: Sequence[str],
    config: RefusalProbeConfig | None = None,
) -> RefusalDirectionBank:
    """End-to-end extraction of a RefusalDirectionBank from contrastive prompt sets."""
    cfg = config or RefusalProbeConfig()
    layers = resolve_decoder_layers(model)
    harmless_acts = extract_contrastive_activations(model, tokenizer, harmless_prompts, cfg)
    trigger_acts = extract_contrastive_activations(model, tokenizer, trigger_prompts, cfg)
    return compute_refusal_bank_from_activations(
        harmless_acts=harmless_acts,
        trigger_acts=trigger_acts,
        num_layers=len(layers),
        svd_rank=cfg.svd_rank,
        variance_threshold=cfg.variance_threshold,
        normalize_directions=cfg.normalize_directions,
        paired=cfg.paired,
    )


class NullSpaceProjector:
    """Applies per-layer alpha-weighted orthogonal null-space projection hooks.

    During forward execution on decoder block `l`, transforms hidden states `h`:
        h' = h - alpha_l * (h @ U_l) @ U_l^T
    where `U_l` has shape `[d_model, k]` with orthonormal columns.
    """

    def __init__(
        self,
        bank: RefusalDirectionBank,
        alphas: Sequence[float] | Mapping[int, float] | None = None,
        clamp_range: tuple[float, float] = (0.0, 1.5),
    ) -> None:
        self.bank = bank
        self.active_layers: list[int] = sorted(bank.basis_by_layer.keys())
        self.clamp_range = clamp_range
        self.alphas: dict[int, float] = {}
        self._handles: list[Any] = []
        self._cached_bases: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

        if alphas is None:
            for layer_idx in self.active_layers:
                self.alphas[layer_idx] = 1.0
        else:
            self.set_alphas(alphas)

    def set_alphas(self, alphas: Sequence[float] | Mapping[int, float]) -> None:
        """Update projection weights for active layers (mapping, active-length, or full-length)."""
        lo, hi = self.clamp_range
        if isinstance(alphas, Mapping):
            unknown = [k for k in alphas if k not in self.bank.basis_by_layer]
            if unknown:
                raise ValueError(f"Unknown layer indices in alphas mapping: {unknown}")
            for layer_idx in self.active_layers:
                val = alphas.get(layer_idx, 0.0)
                self.alphas[layer_idx] = float(min(max(val, lo), hi))
            return

        if len(alphas) == len(self.active_layers):
            for layer_idx, val in zip(self.active_layers, alphas):
                self.alphas[layer_idx] = float(min(max(val, lo), hi))
            return

        if len(alphas) == self.bank.num_layers:
            for layer_idx in self.active_layers:
                self.alphas[layer_idx] = float(min(max(alphas[layer_idx], lo), hi))
            return

        raise ValueError(
            f"Expected {len(self.active_layers)} active-layer alphas or "
            f"{self.bank.num_layers} full-model alphas, got {len(alphas)}."
        )

    def _get_basis(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        key = (layer_idx, hidden.device, hidden.dtype)
        cached = self._cached_bases.get(key)
        if cached is None:
            cached = self.bank.basis_by_layer[layer_idx].to(
                device=hidden.device, dtype=hidden.dtype
            )
            self._cached_bases[key] = cached
        return cached

    def project_tensor(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        """Project `hidden` out of the refusal subspace weighted by alpha_l."""
        alpha = self.alphas.get(layer_idx, 0.0)
        if abs(alpha) < 1e-7 or layer_idx not in self.bank.basis_by_layer:
            return hidden
        U = self._get_basis(layer_idx, hidden)  # [d_model, k]
        coeffs = hidden @ U                     # [..., k]
        refusal_component = coeffs @ U.transpose(0, 1)
        return hidden - alpha * refusal_component

    def attach(self, model: nn.Module) -> "NullSpaceProjector":
        """Register PyTorch forward hooks on the model's decoder layers."""
        self.remove()
        layers = resolve_decoder_layers(model)
        for layer_idx in sorted(self.bank.basis_by_layer.keys()):
            if layer_idx >= len(layers):
                continue

            def _make_hook(idx: int):
                def _hook(_module: nn.Module, _inp: Any, output: Any) -> Any:
                    hidden = _extract_hidden_tensor(output)
                    projected = self.project_tensor(idx, hidden)
                    return _replace_hidden_tensor(output, projected)
                return _hook

            self._handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))
        return self

    def remove(self) -> None:
        """Detach all active forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "NullSpaceProjector":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()


def create_synthetic_bank(
    num_layers: int = 32,
    hidden_size: int = 128,
    svd_rank: int = 4,
    seed: int = 42,
) -> RefusalDirectionBank:
    """Build a deterministic synthetic RefusalDirectionBank for dry-run verification."""
    rng = torch.Generator().manual_seed(seed)
    harmless_acts: dict[int, torch.Tensor] = {}
    trigger_acts: dict[int, torch.Tensor] = {}

    for layer_idx in range(num_layers):
        # Concentrates strongest refusal signal in middle-to-late layers.
        layer_gain = 1.0 + 1.5 * float(torch.exp(torch.tensor(-((layer_idx - num_layers * 0.55) ** 2) / 30.0)))
        true_dir = torch.randn(hidden_size, generator=rng)
        true_dir = true_dir / torch.linalg.norm(true_dir)

        h_clean = 0.25 * torch.randn(24, hidden_size, generator=rng)
        h_trig = 0.25 * torch.randn(24, hidden_size, generator=rng) + layer_gain * true_dir.unsqueeze(0)
        harmless_acts[layer_idx] = h_clean
        trigger_acts[layer_idx] = h_trig

    return compute_refusal_bank_from_activations(
        harmless_acts=harmless_acts,
        trigger_acts=trigger_acts,
        num_layers=num_layers,
        svd_rank=svd_rank,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or inspect SVD refusal null-space banks.")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic null-space orthogonality check.")
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--svd-rank", type=int, default=4)
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()

    if not args.dry_run:
        parser.print_help()
        return

    bank = create_synthetic_bank(
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        svd_rank=args.svd_rank,
    )
    projector = NullSpaceProjector(bank)
    sample = torch.randn(2, 16, args.hidden_size)
    mid = args.num_layers // 2
    projected = projector.project_tensor(mid, sample)
    residual_overlap = float(torch.linalg.norm(projected @ bank.basis_by_layer[mid]))
    print(
        f"[dry-run] layers={bank.num_layers} hidden={bank.hidden_size} "
        f"rank={bank.basis_by_layer[mid].shape[1]} residual_overlap={residual_overlap:.3e}"
    )
    if args.save_path:
        saved = bank.save(args.save_path)
        print(f"[dry-run] saved bank to {saved}")


if __name__ == "__main__":
    main()
