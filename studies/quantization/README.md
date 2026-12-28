# Quantization levels

`gguf_levels/` holds the scripts, test set and saved predictions for the GGUF quantization levels on the 200 Meridian test messages; `gguf_levels/summarize.py` writes `data/results/28_gguf_levels/summary.json` and [`RESULTS_gguf_levels.md`](RESULTS_gguf_levels.md). `encoder_latency_probe.py` times the fp32 and int8 bge-small encoder one message at a time. Workshop notebook 29 reads these results.
