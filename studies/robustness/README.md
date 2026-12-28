# Robustness probes

`attack.py` is a TextFooler-style word-substitution attack written from the paper's Algorithm 1 (workshop notebook 09). `negation_probe.py` is a paired test on 12 Meridian messages that checks whether similarity scores see a negation (chapter 5); it writes `data/results/45_negation_probe/`. `nemo_guardrails_probe/` holds the NeMo Guardrails runs behind workshop notebook 08; see its README.
