# Deterministic by Design: code for the book

Companion code for *Deterministic by Design*, a book in progress for Packt about building AI applications that make controllable, explainable and measurable decisions with small models. Many production decisions (classify a message, score a request, pick a route) are made well by a small encoder with a classification head that returns a probability in one forward pass on a CPU. Large language models handle the cases the small model is unsure about, inside orchestration that checks every output. Every chapter measures its claims on **Meridian**, a fictional travel company whose customer messages go to one of eight departments, and on public benchmarks.

## Chapters

Each chapter of *Deterministic by Design* has a folder with its numbered listings, as a script and as a notebook with the saved output, and a README that names the workshop notebooks the chapter cites:

| Chapter | Folder | Listings in Colab |
| --- | --- | --- |
| 1. Reliable AI by design: deterministic scaffolding and the complexity pyramid | [`ch01/`](ch01/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch01/ch01_listings.ipynb) |
| 2. Evaluation first: measuring AI systems with honest uncertainty | [`ch02/`](ch02/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch02/ch02_listings.ipynb) |
| 3. The small-model landscape: encoders, embeddings and compact LLMs | [`ch03/`](ch03/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch03/ch03_listings.ipynb) |
| 4. Fine-tuning encoders with classification and scoring heads | [`ch04/`](ch04/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch04/ch04_listings.ipynb) |
| 5. Zero-shot routing, selection and contrastive adaptation | [`ch05/`](ch05/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch05/ch05_listings.ipynb) |
| 6. Calibration, conformal prediction and knowing when not to answer | [`ch06/`](ch06/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch06/ch06_listings.ipynb) |
| 7. Controllable and explainable decisions | [`ch07/`](ch07/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch07/ch07_listings.ipynb) |
| 8. Targeted synthetic data for training and testing (listings first; the chapter is being drafted) | [`ch08/`](ch08/) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/ch08/ch08_listings.ipynb) |

Each chapter README has Colab and Kaggle buttons for its notebooks. Run a chapter locally from the repository root with `python run_listings.py ch07/ch07_listings.py ch07/ch07_listings.ipynb`. The workshop notebooks below stay at the root.

## Setup

The commands need [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root. On Windows, write `.venv\Scripts\python.exe` for `.venv/bin/python` and `.venv\Scripts\activate` for `source .venv/bin/activate`.

```bash
git clone https://github.com/benman1/deterministic-ai && cd deterministic-ai
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python --index-strategy unsafe-best-match requirements.lock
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

`.venv/bin/python -m pytest -q` runs the full suite: about 3,100 tests in about two minutes on a laptop. Seven tests skip and print why. Five compare with results stored on the Intel Mac that recorded them, because scikit-learn and the BLAS library give different last digits on other processors, and two need study files that exist only on that machine.

## The data

The Meridian messages (`data/meridian_triage.jsonl`, 1,200 messages split by scenario into 800 training, 200 calibration and 200 test messages) were written by Claude Haiku from route definitions, and the labels are the generator's intent, so every accuracy in the book is a measurement on synthetic text. `data/README.md` describes each file, including the field labels, the linking set and the contrast set that later chapters add.

## Workshops

The repository also holds the notebooks of two Packt live workshops built on the same Meridian router. They stay at the repository root, and the chapter READMEs link the ones each chapter cites.

| Workshop | Date | Notebooks | README |
| --- | --- | --- | --- |
| *Deterministic AI on CPUs: Build low-latency LLM workflows* | 30 October 2026 | 00 to 19 | [workshops/deterministic-ai-on-cpus](workshops/deterministic-ai-on-cpus/README.md) |
| *Build and Run a Private, Local LLM System: Quantized, Offline and Auditable* | 12 December 2026 | 29 and 30, `private_local_llm/` | [workshops/private-local-llm](workshops/private-local-llm/README.md) |

## GPU experiments

`colab/` holds two GPU experiments (a fine-tuned student for notebook 18, and a comparison of repairs for a small model that loops while thinking). See `colab/README.md`; they are untested on a Colab GPU.

## License

MIT, see `LICENSE`. The model weights the notebooks download carry their own licenses (LFM2.5-Encoder-230M uses the LFM Open License v1.0).
