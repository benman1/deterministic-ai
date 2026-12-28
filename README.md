# Deterministic by Design: code for the book

Companion code for *Deterministic by Design*, a book in progress for Packt about building AI applications that make controllable, explainable and measurable decisions with small models. Many production decisions (classify a message, score a request, pick a route) are made well by a small encoder with a classification head that returns a probability in one forward pass on a CPU. Large language models handle the cases the small model is unsure about, inside orchestration that checks every output. Every chapter measures its claims on **Meridian**, a fictional travel company whose customer messages go to one of eight departments, and on public benchmarks.

## Chapters

Each chapter of *Deterministic by Design* has a folder with its numbered listings, as a script and as a notebook with the saved output, and a README that names the workshop notebooks the chapter cites:

| Chapter | Folder | Listings in Colab |
| --- | --- | --- |
| 1. Reliable AI by design: deterministic scaffolding and the complexity pyramid | [`ch01/`](chapters/ch01/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch01/ch01_listings.ipynb) |
| 2. Evaluation first: measuring AI systems with honest uncertainty | [`ch02/`](chapters/ch02/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch02/ch02_listings.ipynb) |
| 3. The small-model landscape: encoders, embeddings and compact LLMs | [`ch03/`](chapters/ch03/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch03/ch03_listings.ipynb) |
| 4. Fine-tuning encoders with classification and scoring heads | [`ch04/`](chapters/ch04/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch04/ch04_listings.ipynb) |
| 5. Zero-shot routing, selection and contrastive adaptation | [`ch05/`](chapters/ch05/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch05/ch05_listings.ipynb) |
| 6. Calibration, conformal prediction and knowing when not to answer | [`ch06/`](chapters/ch06/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch06/ch06_listings.ipynb) |
| 7. Controllable and explainable decisions | [`ch07/`](chapters/ch07/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch07/ch07_listings.ipynb) |
| 8. Targeted synthetic data for training and testing (listings first; the chapter is being drafted) | [`ch08/`](chapters/ch08/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch08/ch08_listings.ipynb) |

Each chapter README has Colab and Kaggle buttons for its notebooks. Run a chapter locally from the repository root with `python tools/run_listings.py chapters/ch07/ch07_listings.py chapters/ch07/ch07_listings.ipynb`.

## Setup

The commands need [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root. On Windows, write `.venv\Scripts\python.exe` for `.venv/bin/python` and `.venv\Scripts\activate` for `source .venv/bin/activate`.

```bash
git clone https://github.com/benman1/deterministic-ai && cd deterministic-ai
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python --index-strategy unsafe-best-match requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .   # the shared meridian helpers in src/
.venv/bin/python -m ipykernel install --user --name deterministic-ai
.venv/bin/python -m pytest -q tests/test_meridian.py  # 4 tests: splits, Wilson, cluster bootstrap
```

`requirements.lock` pins every package, including the dependencies of dependencies, for macOS, Linux and Windows, and takes torch from the PyTorch CPU index on Linux and Windows, so no NVIDIA packages are installed (checked on Linux on 23 December 2026: a fresh clone installed from the lockfile in 8 seconds with torch 2.2.2+cpu, and every chapter 1 listing printed the same counts as on macOS). It was generated from `requirements.txt` with the command at its top; regenerate it after changing `requirements.txt`. The flag `--index-strategy unsafe-best-match` lets uv take each package from whichever of the two indexes has the pinned version.

To install from the looser `requirements.txt` instead on Linux, add the PyTorch CPU index, or `uv` installs the CUDA build of torch and about 2.5 GB of NVIDIA packages that a CPU run never uses:

```bash
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

To open the notebooks in Jupyter:

```bash
source .venv/bin/activate
jupyter lab
```

Pick the `deterministic-ai` kernel (Kernel, then Change Kernel) and run each notebook from the first cell to the last. In VS Code or Cursor, open the notebook file, choose the same kernel from the kernel picker, and use Run All. The pins in `requirements.txt` are the last versions with wheels for an Intel Mac (torch 2.2.2, numpy 1.26, pyarrow 17). On Apple silicon or Linux, newer versions should work but are untested here.

The first run of a listing downloads its models from Hugging Face into `~/.cache/huggingface`. Most listings use only `BAAI/bge-small-en-v1.5` (about 130 MB). Chapters 3 and 5 add ModernBERT models (about 600 MB each) and LFM2.5-Encoder-230M (about 900 MB), and chapter 6 reads the `google/civil_comments` dataset (about 420 MB), so plan for about 3 GB of disk. Once the files are cached, set `HF_HUB_OFFLINE=1` to run without a network connection.

`.venv/bin/python -m pytest -q` runs the full suite: about 3,100 tests in about two minutes on a laptop. 58 tests skip and print why: 37 need the book's outline, which is not in the repository; 13 need files that exist only on the machine that ran a study or built the Hugging Face upload, or an API key in `.env`; 5 compare with results stored on the Intel Mac that recorded them, because scikit-learn and the BLAS library give different last digits on other processors; 1 needs a model that is not yet in the cache; and 2 are card checks that do not apply to that file.

## The data

The Meridian messages (`data/meridian_triage.jsonl`, 1,200 messages split by scenario into 800 training, 200 calibration and 200 test messages) were written by Claude Haiku from route definitions, and the labels are the generator's intent, so every accuracy in the book is a measurement on synthetic text. `data/README.md` describes each file, including the field labels, the linking set and the contrast set that later chapters add.

## Workshops

The repository also holds the notebooks of two Packt live workshops built on the same Meridian router. Each workshop folder has a `notebooks/` folder and a README, and the chapter READMEs link the notebooks each chapter cites.

| Workshop | Date | Notebooks | README |
| --- | --- | --- | --- |
| *Deterministic AI on CPUs: Build low-latency LLM workflows* | 30 October 2026 | 00 to 19 | [workshops/deterministic-ai-on-cpus](workshops/deterministic-ai-on-cpus/README.md) |
| *Build and Run a Private, Local LLM System: Quantized, Offline and Auditable* | 12 December 2026 | 29 and 30, `airlock/` | [workshops/private-local-llm](workshops/private-local-llm/README.md) |

## Repository layout

| Folder | What it holds |
| --- | --- |
| `chapters/` | One folder per book chapter: the numbered listings as a script and as a notebook with saved output, and a README with Colab and Kaggle buttons |
| `workshops/` | The two workshops: their notebooks, the scripts that build some of them, and their helpers |
| `studies/` | Experiments behind numbers in the book and on the slides, one folder per question; see [`studies/README.md`](studies/README.md) |
| `src/meridian/` | Shared helpers the notebooks import: data loader, Wilson and cluster-bootstrap intervals, embeddings cache, timing |
| `data/` | The Meridian messages, the other datasets and every saved result (`data/results/`); see `data/README.md` |
| `release/` | Scripts that package and check the router models published on Hugging Face |
| `colab/` | GPU experiments meant for Colab |
| `tools/` | `run_listings.py`, which runs a chapter's listings and saves the executed notebook |
| `tests/` | The test suite |
| `docs/` | Dated plans and notes for the experiments; they keep the file paths they were written with |
| `figures/` | Figures the notebooks write |

## Where things moved

On 28 December 2026 the scripts and notebooks moved out of the repository root. GitHub does not redirect old file links, so a saved link to an old path needs the new one:

| Old path | New path |
| --- | --- |
| `00_*.ipynb` to `19_*.ipynb` | `workshops/deterministic-ai-on-cpus/notebooks/` |
| `29_*.ipynb`, `30_*.ipynb` | `workshops/private-local-llm/notebooks/` |
| `ch01/` to `ch08/` | `chapters/ch01/` to `chapters/ch08/` |
| `meridian.py` | `src/meridian/__init__.py` (installed with `uv pip install -e .`) |
| `run_listings.py` | `tools/run_listings.py` |
| `build_*.py` | `workshops/<workshop>/build/` |
| `cost_sheet.py`, `distill_encoders.py` | `workshops/deterministic-ai-on-cpus/helpers/` |
| `private_local_llm/` | `workshops/private-local-llm/airlock/` |
| `part2_takeaways.md` | `data/results/18_distillation/part2_takeaways.md` |
| `policy_llm_*.py`, `policy_reason_summary.py`, `refund_*.py`, `null_confidence_probe.py`, `hosted_size_correlation.py` | `studies/policy_llm/` |
| `ncm_*.py`, `qwen_generate.py`, `reference_control.py`, `score_faithfulness.py`, `score_summaries.py` | `studies/faithfulness/` |
| `gate.py`, `dupe_share.py` | `studies/state_gate/` |
| `attack.py`, `negation_probe.py`, `nemo_guardrails_probe/` | `studies/robustness/` |
| `gguf_levels/`, `gguf_levels_tests.py`, `encoder_latency_probe.py`, `RESULTS_gguf_levels.md` | `studies/quantization/` |

## GPU experiments

`colab/` holds two GPU experiments (a fine-tuned student for notebook 18, and a comparison of repairs for a small model that loops while thinking). See `colab/README.md`; they are untested on a Colab GPU.

## License

MIT, see `LICENSE`. The model weights the notebooks download carry their own licenses (LFM2.5-Encoder-230M uses the LFM Open License v1.0).
