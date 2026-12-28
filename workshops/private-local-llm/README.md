# Workshop: Build and Run a Private, Local LLM System

Companion material for the Packt live workshop *Build and Run a Private, Local LLM System: Quantized, Offline and Auditable*. Clone this repository and install the environment as described in the [main README](../../README.md#setup). Paths below are relative to the repository root.

| What | Where |
| :---- | :---- |
| Airlock check for a model file (SHA-256, format, chat template, bytes after the last tensor); 10 tests | `workshops/private-local-llm/airlock/airlock_check.py`, `workshops/private-local-llm/airlock/test_airlock_check.py` |
| Our probes cited on the slides: llama-server strace and network-namespace runs, KV-cache probes, chat template sanity, RAM by format | `workshops/private-local-llm/airlock/results/` |
| Quantization levels on the 200-message routing task: scripts, saved predictions, summary table | `studies/quantization/gguf_levels/`, `data/results/28_gguf_levels/`, `studies/quantization/RESULTS_gguf_levels.md` |
| Two non-Chinese 3B models on the same routing task | `data/results/39_alt_models_gate/` |
| Release gate, cost sheet | `studies/state_gate/gate.py`, `workshops/deterministic-ai-on-cpus/helpers/cost_sheet.py` |
| Workshop notebooks 29 and 30: quantize and gate a local model; run the cascade offline with records. Records module with 12 tests | `notebooks/29_quantize_and_gate_a_local_llm.ipynb`, `notebooks/30_offline_and_auditable_run.ipynb`, `workshops/private-local-llm/airlock/audit.py`, `workshops/private-local-llm/airlock/test_audit.py` |

Notebooks 29 and 30 start a local `llama-server`. They look for the llama.cpp build b12318 in `local_llm_bin/llama-b12318` (set `LLAMA_DIR` to use another folder) and for `local_llm_bin/Qwen3-0.6B-Q8_0.gguf` (set `GGUF`). The folder is git-ignored. For macOS on Intel:

```bash
mkdir -p local_llm_bin && cd local_llm_bin
gh release download b12318 -R ggml-org/llama.cpp -p "llama-b12318-bin-macos-x64.tar.gz" && tar xzf llama-b12318-bin-macos-x64.tar.gz
curl -L -o Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
shasum -a 256 Qwen3-0.6B-Q8_0.gguf   # 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031, the value the Hub lists
```

For other systems pick the matching archive name from the release page. To rebuild a notebook from the repo root: `.venv/bin/python workshops/private-local-llm/build/build_notebook29.py` or `build_notebook30.py` in the same folder (about 4 minutes each on a 4-core Intel laptop).

You also need a Qwen3-1.7B 4-bit GGUF file for the slide examples. The workshop hands out the file on a shared drive. Check a file before it enters your machine:

```bash
python workshops/private-local-llm/airlock/airlock_check.py MODEL.gguf --sha256 <hash from the model page>
python -m pytest -q workshops/private-local-llm/airlock/test_airlock_check.py
```

## Notebooks

| Notebook | What it does | Needs | Open |
| :---- | :---- | :---- | :---- |
| `29_quantize_and_gate_a_local_llm` | Quantization by hand, the recorded 16, 8 and 4-bit results with intervals, a paired comparison and a release gate per build, and a live constrained-output test | `local_llm_bin/` (see above); `00` for the data | [GitHub](https://github.com/benman1/deterministic-ai/blob/main/workshops/private-local-llm/notebooks/29_quantize_and_gate_a_local_llm.ipynb), [Colab](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/private-local-llm/notebooks/29_quantize_and_gate_a_local_llm.ipynb) |
| `30_offline_and_auditable_run` | The encoder-first cascade with a local llama-server, outbound connections blocked, a manifest, an insert-only hash-chained decision log, replay, an evidence pack, a checklist and an escalation-rate alarm | `local_llm_bin/`; `00`, `01` | [GitHub](https://github.com/benman1/deterministic-ai/blob/main/workshops/private-local-llm/notebooks/30_offline_and_auditable_run.ipynb), [Colab](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/private-local-llm/notebooks/30_offline_and_auditable_run.ipynb) |

Each notebook writes its numbers to `data/results/<notebook>.json`. The workshop slides quote those files.
