# Studies

Experiments behind numbers in the book and the workshop slides. Each folder answers one question, holds the scripts that produced the numbers, and writes its results under `data/results/`. Run every script from the repository root after the setup in the [main README](../README.md#setup), for example `python studies/policy_llm/policy_llm_cases.py --check`.

| Folder | Question | Used in | Results |
| --- | --- | --- | --- |
| [`policy_llm/`](policy_llm/) | Can a small language model apply a refund policy written in its prompt, and how does it compare with the same policy as code and checked by a solver? | Chapter 7, controllable and explainable decisions | `data/results/RESULTS_policy_llm.md`, `data/results/RESULTS_policy_reason.md` |
| [`faithfulness/`](faithfulness/) | Do the summaries of a cheaper generator stay faithful to their articles, compared with small LLMs and the human references? | Chapter 3, the small-model landscape | `data/results/RESULTS_ncm_faithfulness.md` |
| [`state_gate/`](state_gate/) | Which tools may an agent call, decided from session state alone, and how many messages repeat an earlier one? | The cascades chapter (not drafted yet) | `data/results/RESULTS_gate_rules_dupes.md`, `data/results/RESULTS_workflow_authoring.md` |
| [`robustness/`](robustness/) | Does a word-substitution attack flip the router, does similarity see negation, and what do NeMo Guardrails checks catch? | Chapter 5 (negation), workshop notebooks 08 and 09 | `data/results/45_negation_probe/`, files in `robustness/nemo_guardrails_probe/` |
| [`quantization/`](quantization/) | What do GGUF quantization levels cost in accuracy and speed on the 200 test messages, and how fast is an int8 encoder? | Chapter 3; workshop notebook 29 | [`quantization/RESULTS_gguf_levels.md`](quantization/RESULTS_gguf_levels.md), `data/results/28_gguf_levels/` |

The tests for these scripts are in `tests/` and run with the full suite.
