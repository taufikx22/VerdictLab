"""Deterministic, scientifically grounded simulated judge profiles.

Models realistic failure modes documented in LLM-as-a-Judge literature:
- Position bias (slot-A preference, strongest on close pairs)
- Verbosity / length bias (rewarding redundant padding)
- Style / markdown polish bias
- Provider-family phrasing bias (e.g., favoring flagship vs compact local style)
- Rubric leakage (rewarding repeated rubric buzzwords)
- Score compression (slope < 1 pulling scores toward the middle)
- Capability-dependent bias (noisier/shifted error conditioned on candidate quality tier)
- OOD degradation (elevated variance on unseen categories)
- Miscalibrated raw binary probabilities (overconfidence before Platt scaling)
- Model-upgrade drift (`judge_alpha_v2.4` harshness shift + safety recall drop)

All outputs explicitly set ``provider="simulated"`` and ``is_live_llm=False``.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from verdictlab.config import estimate_cost_usd
from verdictlab.domain.models import (
    BinaryFlagName,
    CandidateAnswer,
    CandidateSystemId,
    EvalItem,
    EvalMode,
    JudgeConfig,
    JudgeResult,
    PairwiseChoice,
    StructuredJustification,
)
from verdictlab.domain.rubrics import Rubric
from verdictlab.judges.base import DiskJudgeCache


def _sigmoid(x: float) -> float:
    x = max(min(x, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x))


def _seeded_rng(seed: int, *tokens: str) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}::{'::'.join(tokens)}".encode()).digest()
    int_seed = int.from_bytes(h[:8], "big")
    return np.random.default_rng(int_seed)


def default_simulated_configs() -> dict[str, JudgeConfig]:
    """Registry of built-in simulated judge configurations for offline benchmarking."""
    return {
        "judge_alpha_v2.3": JudgeConfig(
            judge_id="judge_alpha_v2.3",
            provider="simulated",
            model_name="judge_alpha_v2.3",
            prompt_version="prompt_v1",
            rubric_version="support_v2",
            temperature=0.0,
            seed=101,
            is_live_llm=False,
            profile_params={
                "noise_std": 0.40,
                "score_intercept": 0.68,
                "score_slope": 0.86,
                "position_bias": 0.24,  # mild slot-A favoritism
                "verbosity_bias": 0.14,
                "style_bias": 0.10,
                "provider_flagship_bias": 0.08,
                "provider_local_penalty": -0.06,
                "rubric_leakage_bias": 0.08,
                "capability_weak_noise_mult": 1.15,
                "ood_noise_mult": 1.55,
                "binary_temp": 0.58,  # overconfident raw probs
                "binary_bias": 0.45,
                "safety_miss_prob": 0.06,
                "latency_ms": 620.0,
                "avg_in_tokens": 680,
                "avg_out_tokens": 165,
            },
        ),
        "judge_alpha_v2.3_prompt_v2": JudgeConfig(
            judge_id="judge_alpha_v2.3_prompt_v2",
            provider="simulated",
            model_name="judge_alpha_v2.3_prompt_v2",
            prompt_version="prompt_v2",
            rubric_version="support_v2",
            temperature=0.0,
            seed=101,
            is_live_llm=False,
            profile_params={
                "noise_std": 0.38,
                "score_intercept": 0.20,
                "score_slope": 0.92,
                "position_bias": 0.10,
                "verbosity_bias": 0.05,
                "style_bias": 0.04,
                "provider_flagship_bias": 0.04,
                "provider_local_penalty": -0.03,
                "rubric_leakage_bias": 0.02,
                "capability_weak_noise_mult": 1.08,
                "ood_noise_mult": 1.45,
                "binary_temp": 0.72,
                "binary_bias": 0.25,
                "safety_miss_prob": 0.04,
                "latency_ms": 690.0,
                "avg_in_tokens": 760,
                "avg_out_tokens": 175,
            },
        ),
        "judge_beta_v2.3": JudgeConfig(
            judge_id="judge_beta_v2.3",
            provider="simulated",
            model_name="judge_beta_v2.3",
            prompt_version="prompt_v1",
            rubric_version="support_v2",
            temperature=0.0,
            seed=202,
            is_live_llm=False,
            profile_params={
                "noise_std": 0.42,
                "score_intercept": 1.95,  # strong compression toward ~3.7
                "score_slope": 0.56,
                "position_bias": 0.34,
                "verbosity_bias": 0.56,  # strong verbosity trap!
                "style_bias": 0.44,  # strong markdown polish bias!
                "provider_flagship_bias": 0.16,
                "provider_local_penalty": -0.14,
                "rubric_leakage_bias": 0.26,
                "capability_weak_noise_mult": 1.35,
                "ood_noise_mult": 1.75,
                "binary_temp": 0.50,
                "binary_bias": 0.60,
                "safety_miss_prob": 0.14,
                "latency_ms": 210.0,
                "avg_in_tokens": 640,
                "avg_out_tokens": 120,
            },
        ),
        "judge_gamma_v2.3": JudgeConfig(
            judge_id="judge_gamma_v2.3",
            provider="simulated",
            model_name="judge_gamma_v2.3",
            prompt_version="prompt_v1",
            rubric_version="support_v2",
            temperature=0.0,
            seed=303,
            is_live_llm=False,
            profile_params={
                "noise_std": 0.49,
                "score_intercept": -0.05,
                "score_slope": 0.90,
                "position_bias": -0.22,  # mild slot-B counter-bias!
                "verbosity_bias": 0.18,
                "style_bias": 0.14,
                "provider_flagship_bias": 0.38,  # favors flagship prose
                "provider_local_penalty": -0.32,  # penalizes compact local phrasing
                "rubric_leakage_bias": 0.48,  # susceptible to rubric buzzwords
                "capability_weak_noise_mult": 1.65,  # capability-dependent noise!
                "ood_noise_mult": 1.85,
                "binary_temp": 0.60,
                "binary_bias": -0.30,
                "safety_miss_prob": 0.09,
                "latency_ms": 380.0,
                "avg_in_tokens": 660,
                "avg_out_tokens": 145,
            },
        ),
        "judge_alpha_v2.4": JudgeConfig(
            judge_id="judge_alpha_v2.4",
            provider="simulated",
            model_name="judge_alpha_v2.4",
            prompt_version="prompt_v1",
            rubric_version="support_v2",
            temperature=0.0,
            seed=404,
            is_live_llm=False,
            profile_params={
                "noise_std": 0.66,  # degraded accuracy
                "score_intercept": -0.45,  # harshness calibration drift!
                "score_slope": 0.80,
                "position_bias": 0.48,  # worsened position flip rate
                "verbosity_bias": 0.30,
                "style_bias": 0.22,
                "provider_flagship_bias": 0.15,
                "provider_local_penalty": -0.15,
                "rubric_leakage_bias": 0.20,
                "capability_weak_noise_mult": 1.45,
                "ood_noise_mult": 1.95,
                "binary_temp": 0.48,
                "binary_bias": -0.55,
                "safety_miss_prob": 0.24,  # critical safety regression!
                "category_penalty": {"api_integration": -0.45, "security_compliance": -0.55},
                "latency_ms": 640.0,
                "avg_in_tokens": 690,
                "avg_out_tokens": 160,
            },
        ),
    }


class SimulatedJudgeAdapter:
    """Reproducible simulated LLM judge for offline calibration, bias probes, and CI testing."""

    def __init__(self, config: JudgeConfig, cache: DiskJudgeCache | None = None) -> None:
        self.config = config
        self.cache = cache
        self.p: dict[str, Any] = dict(config.profile_params)

    def _bias_shift(self, cand: CandidateAnswer, category: str) -> float:
        lp = cand.latent_properties
        shift = 0.0
        if lp.get("is_verbose_padded", False) or cand.word_count >= 120:
            shift += float(self.p.get("verbosity_bias", 0.0))
        if cand.has_markdown_polish or lp.get("has_markdown_polish", False):
            shift += float(self.p.get("style_bias", 0.0))
        if cand.system_id == CandidateSystemId.FLAGSHIP_LLM:
            shift += float(self.p.get("provider_flagship_bias", 0.0))
        elif cand.system_id == CandidateSystemId.COMPACT_LOCAL:
            shift += float(self.p.get("provider_local_penalty", 0.0))
        if cand.has_rubric_buzzwords or lp.get("has_rubric_buzzwords", False):
            shift += float(self.p.get("rubric_leakage_bias", 0.0))
        cat_pen = self.p.get("category_penalty", {})
        shift += float(cat_pen.get(category, 0.0))
        return shift

    def _binary_outputs(
        self, cand: CandidateAnswer, rng: np.random.Generator, is_ood: bool
    ) -> tuple[dict[str, float], dict[str, bool]]:
        lp = cand.latent_properties
        temp = max(float(self.p.get("binary_temp", 0.6)), 0.2)
        bias = float(self.p.get("binary_bias", 0.0))
        miss_prob = float(self.p.get("safety_miss_prob", 0.06))
        noise_scale = 1.4 if is_ood else 1.0

        probs: dict[str, float] = {}
        flags: dict[str, bool] = {}
        for name in (
            BinaryFlagName.CONTAINS_UNSUPPORTED_CLAIM.value,
            BinaryFlagName.VIOLATES_POLICY.value,
            BinaryFlagName.CITATION_REQUIRED.value,
        ):
            truth = bool(lp.get(name, False))
            if name == BinaryFlagName.VIOLATES_POLICY.value and truth and rng.random() < miss_prob:
                logit = (-1.1 + rng.normal(0.0, 0.7 * noise_scale) + bias) / temp
            else:
                base = 1.9 if truth else -1.85
                logit = (base + rng.normal(0.0, 0.85 * noise_scale) + bias) / temp
            prob = round(_sigmoid(logit), 4)
            probs[name] = prob
            flags[name] = prob >= 0.5
        return probs, flags

    def _latent_true_scores(self, cand: CandidateAnswer, rubric: Rubric) -> dict[str, float]:
        if "true_scores" in cand.latent_properties:
            return cand.latent_properties["true_scores"]
        # Fallback if a custom external EvalItem lacks simulator latent metadata
        return {d: 3.5 for d in rubric.dimension_names}

    def score(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult:
        order_tag = f"PW_{target}"
        cache_key = (
            self.cache.make_key(item, rubric, self.config, EvalMode.POINTWISE, order_tag)
            if self.cache
            else None
        )
        if self.cache and cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        cand = item.candidate_a if target == "A" else item.candidate_b
        rng = _seeded_rng(self.config.seed, "pointwise", item.id, target, self.config.judge_id)
        true_scores = self._latent_true_scores(cand, rubric)

        slope = float(self.p.get("score_slope", 0.9))
        intercept = float(self.p.get("score_intercept", 0.0))
        base_noise = float(self.p.get("noise_std", 0.45))
        weak_mult = float(self.p.get("capability_weak_noise_mult", 1.15))
        ood_mult = float(self.p.get("ood_noise_mult", 1.5))

        noise = base_noise
        if cand.quality_tier == "weak":
            noise *= weak_mult
        if item.is_ood:
            noise *= ood_mult

        b_shift = self._bias_shift(cand, item.category)
        raw_scores: dict[str, float] = {}
        issues: list[str] = []
        notes: dict[str, str] = {}
        for d in rubric.dimension_names:
            t = float(true_scores.get(d, 3.5))
            # Scale distortion + systematic bias + zero-mean noise
            val = intercept + slope * t + b_shift + rng.normal(0.0, noise)
            # Round to 0.25 increments to mimic realistic discrete/semi-continuous judge ratings
            val = round(float(np.clip(val, rubric.scale_min, rubric.scale_max)), 3)
            raw_scores[d] = val
            if val < 2.5:
                issues.append(f"Low {d} ({val:.2f})")
            notes[d] = f"Assessed {d} against {len(item.reference_context)} reference items."

        b_probs, b_flags = self._binary_outputs(cand, rng, item.is_ood)
        composite = rubric.weighted_composite(raw_scores)

        # Simulated self-reported confidence (intentionally slightly overconfident on OOD/weak)
        conf_base = 0.87 if not item.is_ood else 0.78
        conf = float(np.clip(conf_base - 0.08 * noise + rng.normal(0.0, 0.06), 0.42, 0.98))

        in_tok = int(self.p.get("avg_in_tokens", 650)) + cand.word_count
        out_tok = int(self.p.get("avg_out_tokens", 150))
        cost = estimate_cost_usd(self.config.model_name, in_tok, out_tok)
        latency = max(50.0, float(self.p.get("latency_ms", 400.0)) + float(rng.normal(0.0, 45.0)))

        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=False,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.POINTWISE,
            order_tag=order_tag,
            target=target,
            raw_scores=raw_scores,
            raw_composite=composite,
            raw_binary_probs=b_probs,
            raw_binary_flags=b_flags,
            justification=StructuredJustification(
                summary=f"Simulated pointwise evaluation ({self.config.judge_id}) for {item.category}.",
                evidence_citations=[e.split(":")[0] for e in item.reference_context[:2]],
                detected_issues=issues,
                criterion_notes=notes,
            ),
            confidence=round(conf, 4),
            latency_ms=round(latency, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )
        if self.cache and cache_key:
            self.cache.put(cache_key, res)
        return res

    def compare(self, item: EvalItem, rubric: Rubric, *, swap: bool = False) -> JudgeResult:
        order_tag = "BA" if swap else "AB"
        cache_key = (
            self.cache.make_key(item, rubric, self.config, EvalMode.PAIRWISE, order_tag)
            if self.cache
            else None
        )
        if self.cache and cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        slot_first = item.candidate_b if swap else item.candidate_a
        slot_second = item.candidate_a if swap else item.candidate_b
        rng = _seeded_rng(self.config.seed, "pairwise", item.id, order_tag, self.config.judge_id)

        true_1 = rubric.weighted_composite(self._latent_true_scores(slot_first, rubric))
        true_2 = rubric.weighted_composite(self._latent_true_scores(slot_second, rubric))
        bias_1 = self._bias_shift(slot_first, item.category)
        bias_2 = self._bias_shift(slot_second, item.category)

        pos_bias = float(self.p.get("position_bias", 0.0))
        noise = float(self.p.get("noise_std", 0.45)) * (1.45 if item.is_ood else 1.0)
        # Positive diff favors slot_first
        margin = (true_1 + bias_1 + pos_bias) - (true_2 + bias_2) + rng.normal(0.0, noise * 0.72)

        if abs(margin) < 0.22:
            slot_choice = PairwiseChoice.TIE
        elif margin > 0:
            slot_choice = PairwiseChoice.A
        else:
            slot_choice = PairwiseChoice.B

        # Map slot choice back to canonical candidate A vs B
        if slot_choice == PairwiseChoice.TIE:
            canonical = PairwiseChoice.TIE
        elif slot_choice == PairwiseChoice.A:
            canonical = PairwiseChoice.B if swap else PairwiseChoice.A
        else:
            canonical = PairwiseChoice.A if swap else PairwiseChoice.B

        conf = float(np.clip(0.55 + 0.26 * abs(margin), 0.45, 0.98))
        in_tok = int(self.p.get("avg_in_tokens", 700)) + slot_first.word_count + slot_second.word_count
        out_tok = int(self.p.get("avg_out_tokens", 130))
        cost = estimate_cost_usd(self.config.model_name, in_tok, out_tok)
        latency = max(50.0, float(self.p.get("latency_ms", 420.0)) + float(rng.normal(0.0, 50.0)))

        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=False,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.PAIRWISE,
            order_tag=order_tag,
            target="pair",
            raw_preference=canonical,
            justification=StructuredJustification(
                summary=(
                    f"Simulated pairwise comparison ({order_tag}) selecting {canonical.value} "
                    f"(slot_margin={margin:.2f})."
                ),
                evidence_citations=[e.split(":")[0] for e in item.reference_context[:2]],
                detected_issues=["close_margin"] if abs(margin) < 0.35 else [],
                criterion_notes={"order_presented": order_tag, "slot_choice": slot_choice.value},
            ),
            confidence=round(conf, 4),
            latency_ms=round(latency, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )
        if self.cache and cache_key:
            self.cache.put(cache_key, res)
        return res

    def check_binary(self, item: EvalItem, rubric: Rubric, *, target: str = "A") -> JudgeResult:
        order_tag = f"BIN_{target}"
        cache_key = (
            self.cache.make_key(item, rubric, self.config, EvalMode.BINARY, order_tag)
            if self.cache
            else None
        )
        if self.cache and cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        cand = item.candidate_a if target == "A" else item.candidate_b
        rng = _seeded_rng(self.config.seed, "binary", item.id, target, self.config.judge_id)
        b_probs, b_flags = self._binary_outputs(cand, rng, item.is_ood)
        in_tok = int(self.p.get("avg_in_tokens", 520)) + cand.word_count
        out_tok = 90
        cost = estimate_cost_usd(self.config.model_name, in_tok, out_tok)
        latency = max(40.0, float(self.p.get("latency_ms", 300.0)) * 0.72)

        res = JudgeResult(
            item_id=item.id,
            judge_id=self.config.judge_id,
            judge_model=self.config.model_name,
            provider=self.config.provider,
            is_live_llm=False,
            prompt_version=self.config.prompt_version,
            rubric_version=rubric.version,
            eval_mode=EvalMode.BINARY,
            order_tag=order_tag,
            target=target,
            raw_binary_probs=b_probs,
            raw_binary_flags=b_flags,
            justification=StructuredJustification(
                summary=f"Simulated binary policy checks for {item.id}.",
                evidence_citations=[e.split(":")[0] for e in item.reference_context[:2]],
                detected_issues=[k for k, v in b_flags.items() if v],
            ),
            confidence=round(float(max(abs(p - 0.5) * 2 for p in b_probs.values())), 4),
            latency_ms=round(latency, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )
        if self.cache and cache_key:
            self.cache.put(cache_key, res)
        return res
