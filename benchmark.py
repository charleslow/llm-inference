"""
LLM Inference Benchmark

Benchmarks local LLM inference using Ollama, measuring generation speed,
time-to-first-token, and response quality across different prompts and models.

Usage:
    # Install ollama first: https://ollama.com/download
    # Then pull a model:
    ollama pull qwen3.5:0.8b

    # Run benchmarks:
    python benchmark.py                          # defaults: qwen3.5:0.8b, no thinking
    python benchmark.py --model qwen3:0.6b       # different model
    python benchmark.py --think                   # enable thinking mode
    python benchmark.py --prompts factual code    # specific prompt categories
    python benchmark.py --output results.json     # save results to file
"""

import argparse
import json
import time
import sys
from dataclasses import dataclass, asdict
from typing import Optional

import requests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434"

# Test prompts organized by category
PROMPTS = {
    "factual": {
        "prompt": "What is the capital of France? Answer in one word.",
        "expected_contains": "paris",
        "description": "Simple factual recall — tests basic knowledge retrieval",
    },
    "code": {
        "prompt": (
            "Write a Python function that finds the longest common subsequence "
            "of two strings using dynamic programming. Include type hints and "
            "a brief docstring."
        ),
        "expected_contains": "def",
        "description": "Code generation — tests structured output and algorithm knowledge",
    },
    "reasoning": {
        "prompt": (
            "A farmer has 17 sheep. All but 9 die. How many sheep are left? "
            "Think carefully before answering."
        ),
        "expected_contains": "9",
        "description": "Trick reasoning question — tests reading comprehension",
    },
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class InferenceMetrics:
    """Metrics captured from a single inference run."""

    model: str
    prompt_category: str
    prompt_text: str
    thinking_enabled: bool
    response_text: str
    total_tokens_generated: int
    generation_speed_tps: float  # tokens per second (generation only)
    prompt_eval_speed_tps: float  # tokens per second (prompt evaluation)
    time_to_first_token_s: float
    total_time_s: float
    quality_pass: bool  # whether response contains expected substring


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------


def check_ollama_running() -> bool:
    """Verify that the Ollama server is reachable."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def list_models() -> list[str]:
    """Return a list of locally available model names."""
    resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
    resp.raise_for_status()
    return [m["name"] for m in resp.json().get("models", [])]


def generate(
    model: str,
    prompt: str,
    think: bool = False,
    max_tokens: int = 512,
) -> tuple[str, dict]:
    """
    Call the Ollama /api/generate endpoint with streaming to measure TTFT.

    Returns (response_text, timing_metadata).

    The streaming approach lets us measure time-to-first-token accurately
    by recording when the first chunk arrives, rather than waiting for the
    full response.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
        },
    }

    # Disable thinking mode by injecting a system prompt
    if not think:
        payload["system"] = "/no_think"

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None

    response_chunks: list[str] = []

    with requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)

            # Record time-to-first-token on the first content chunk
            if t_first_token is None and chunk.get("response"):
                t_first_token = time.perf_counter()

            response_chunks.append(chunk.get("response", ""))

            # The final chunk contains aggregate timing stats
            if chunk.get("done"):
                t_end = time.perf_counter()
                meta = {
                    "total_duration_ns": chunk.get("total_duration", 0),
                    "prompt_eval_count": chunk.get("prompt_eval_count", 0),
                    "prompt_eval_duration_ns": chunk.get("prompt_eval_duration", 0),
                    "eval_count": chunk.get("eval_count", 0),
                    "eval_duration_ns": chunk.get("eval_duration", 0),
                    "wall_time_s": t_end - t_start,
                    "ttft_s": (
                        (t_first_token - t_start) if t_first_token else t_end - t_start
                    ),
                }
                break

    return "".join(response_chunks), meta


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_single_benchmark(
    model: str,
    category: str,
    prompt_config: dict,
    think: bool,
) -> InferenceMetrics:
    """Run a single prompt benchmark and return structured metrics."""
    prompt_text = prompt_config["prompt"]
    expected = prompt_config["expected_contains"]

    print(f"  [{category}] Generating...", end="", flush=True)
    response_text, meta = generate(model, prompt_text, think=think)
    print(f" done ({meta['wall_time_s']:.1f}s)")

    # Derive tokens-per-second from Ollama's own timing
    eval_count = meta["eval_count"]
    eval_duration_s = meta["eval_duration_ns"] / 1e9 if meta["eval_duration_ns"] else 1
    prompt_eval_duration_s = (
        meta["prompt_eval_duration_ns"] / 1e9
        if meta["prompt_eval_duration_ns"]
        else 1
    )
    prompt_eval_count = meta["prompt_eval_count"]

    return InferenceMetrics(
        model=model,
        prompt_category=category,
        prompt_text=prompt_text,
        thinking_enabled=think,
        response_text=response_text.strip(),
        total_tokens_generated=eval_count,
        generation_speed_tps=round(eval_count / eval_duration_s, 1),
        prompt_eval_speed_tps=round(prompt_eval_count / prompt_eval_duration_s, 1),
        time_to_first_token_s=round(meta["ttft_s"], 3),
        total_time_s=round(meta["wall_time_s"], 1),
        quality_pass=expected.lower() in response_text.lower(),
    )


def run_benchmarks(
    model: str,
    categories: list[str],
    think: bool,
) -> list[InferenceMetrics]:
    """Run benchmarks across all specified prompt categories."""
    results = []
    for category in categories:
        if category not in PROMPTS:
            print(f"  Warning: unknown prompt category '{category}', skipping")
            continue
        metrics = run_single_benchmark(model, category, PROMPTS[category], think)
        results.append(metrics)
    return results


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def print_results_table(results: list[InferenceMetrics]) -> None:
    """Print a formatted results table to stdout."""
    if not results:
        print("No results to display.")
        return

    print("\n" + "=" * 80)
    print(f"  Model: {results[0].model}")
    print(f"  Thinking: {'enabled' if results[0].thinking_enabled else 'disabled'}")
    print("=" * 80)

    # Header
    print(
        f"  {'Category':<12} {'Tokens':>7} {'Gen tok/s':>10} "
        f"{'TTFT':>7} {'Total':>7} {'Pass':>6}"
    )
    print("-" * 80)

    for r in results:
        status = "✅" if r.quality_pass else "❌"
        print(
            f"  {r.prompt_category:<12} {r.total_tokens_generated:>7} "
            f"{r.generation_speed_tps:>9.1f} {r.time_to_first_token_s:>6.2f}s "
            f"{r.total_time_s:>6.1f}s {status:>5}"
        )

    print("-" * 80)

    # Summary stats
    avg_tps = sum(r.generation_speed_tps for r in results) / len(results)
    avg_ttft = sum(r.time_to_first_token_s for r in results) / len(results)
    print(f"  Average generation speed: {avg_tps:.1f} tok/s")
    print(f"  Average TTFT: {avg_ttft:.3f}s")
    print()


def save_results(results: list[InferenceMetrics], path: str) -> None:
    """Save results as JSON for later analysis."""
    data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": [asdict(r) for r in results],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Results saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local LLM inference via Ollama",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model",
        default="qwen3.5:0.8b",
        help="Ollama model name (default: qwen3.5:0.8b)",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(PROMPTS.keys()),
        choices=list(PROMPTS.keys()),
        help="Which prompt categories to run (default: all)",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable thinking/reasoning mode",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to a JSON file",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available Ollama models and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Preflight: ensure Ollama is running
    if not check_ollama_running():
        print("Error: Ollama is not running. Start it with: ollama serve")
        sys.exit(1)

    # List models mode
    if args.list_models:
        models = list_models()
        print("Available models:")
        for m in models:
            print(f"  - {m}")
        return

    print(f"\nBenchmarking {args.model} (thinking={'on' if args.think else 'off'})")
    print(f"Prompts: {', '.join(args.prompts)}\n")

    results = run_benchmarks(args.model, args.prompts, args.think)

    print_results_table(results)

    # Print individual responses for review
    for r in results:
        print(f"\n--- [{r.prompt_category}] Response ---")
        # Truncate long responses for readability
        text = r.response_text
        if len(text) > 500:
            text = text[:500] + "\n... (truncated)"
        print(text)

    if args.output:
        save_results(results, args.output)


if __name__ == "__main__":
    main()
