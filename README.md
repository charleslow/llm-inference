# llm-inference

Benchmark local LLM inference using [Ollama](https://ollama.com/), measuring generation speed, time-to-first-token, and response quality across configurable prompts.

## Quick Start

```bash
# Setup: install Ollama and pull a model
chmod +x setup_ollama.sh
./setup_ollama.sh                    # defaults to qwen3.5:0.8b

# Run benchmarks
pip install -r requirements.txt
python benchmark.py                  # run all prompts, no thinking
python benchmark.py --think          # enable thinking/reasoning mode
python benchmark.py --model qwen3:0.6b --prompts factual reasoning
python benchmark.py --output results.json
```

## What It Measures

| Metric | Description |
|--------|-------------|
| **Generation speed** (tok/s) | How fast the model produces output tokens |
| **Prompt eval speed** (tok/s) | How fast the model processes the input prompt |
| **TTFT** | Time to first token — perceived latency |
| **Total time** | Wall-clock time for the full request |
| **Quality pass** | Whether the response contains expected content |

## Test Prompts

- **Factual**: Simple knowledge recall ("Capital of France?")
- **Code**: Algorithm implementation (longest common subsequence)
- **Reasoning**: Trick question requiring careful reading

## Architecture

```
benchmark.py       # Main benchmark runner — CLI, Ollama client, metrics
setup_ollama.sh    # One-command setup for Ollama + model download
requirements.txt   # Python dependencies (just requests)
```

The benchmark uses Ollama's streaming API to accurately measure time-to-first-token, and extracts generation statistics from Ollama's response metadata rather than estimating them.

## Sample Results (Qwen 3.5 0.8B Q4, CPU-only)

```
  Category     Tokens  Gen tok/s    TTFT   Total   Pass
  factual           2       21.2   0.42s    2.8s     ✅
  code            500        9.3   0.51s   56.0s     ✅
  reasoning       200        9.7   0.62s   22.0s     ✅
```
