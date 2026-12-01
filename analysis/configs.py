from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    label: str
    run: str
    baseline: str
    benchmarks: tuple[str, ...]


AIME_AMC = ("AIME24", "AIME25", "AIMO")
PAIRS = {
    "deepseek": Pair("DeepSeek", "ada-r1distill1.5b-vanilla", "oprd-r1distill1.5b-vanilla", AIME_AMC),
    "llama3b": Pair("Llama-3.2-3B", "ada-llama3.2-3b", "ada-llama3.2-3b-baselines", ("MATH-500",)),
    "qwen3_4b": Pair("Qwen3-4B", "ada-qwen3-4b", "ada-qwen3-4b-baselines", AIME_AMC),
}
BENCHMARK_LABELS = {"AIME24": "AIME 2024", "AIME25": "AIME 2025", "AIMO": "AMC", "MATH-500": "MATH-500"}

SETTINGS = (
    ("", "OPRD (uniform)", ("uniform",)),
    ("Equal shares", "static", ("eqshare", "eqshare@2")),
    ("Equal shares", "dynamic", ("equal",)),
    ("Depth emphasis, 60% on", "layers 1-10", ("focus1_10",)),
    ("Depth emphasis, 60% on", "layers 11-19", ("focus11_19",)),
    ("Depth emphasis, 60% on", "layers 20-28", ("focus20_28",)),
    ("Dynamic weighting strategies", "robust gap", ("gap_robust",)),
    ("Dynamic weighting strategies", "uncertainty", ("uncertainty",)),
    ("Dynamic weighting strategies", "DWA", ("dwa",)),
    ("Dynamic weighting strategies", "GradNorm", ("gradnorm",)),
    ("Dynamic weighting strategies", "curriculum, shallow to deep", ("curriculum",)),
    ("Dynamic weighting strategies", "curriculum, deep to shallow", ("curriculum_rev",)),
    ("Dynamic weighting strategies", "outcome-aware", ("outcome",)),
    ("Layer subsets, only", "layer 28", ("last28",)),
    ("Layer subsets, only", "layers 20-28", ("deep20_28",)),
    ("Layer subsets, only", "layers 11-19", ("mid11_19",)),
    ("Layer subsets, only", "layers 1-10", ("shallow1_10",)),
    ("Layer subsets, only", "every 4th layer", ("every4",)),
    ("", "OPD, top-16 logits", ("opd",)),
    ("", "OPSD, top-16 logits, answer hint", ("opsd",)),
)


def run_name(pair: Pair, method: str) -> str:
    method, _, seed = method.partition("@")
    return f"{pair.run}-{method}-s100" + (f"-seed{seed}" if seed else "")
