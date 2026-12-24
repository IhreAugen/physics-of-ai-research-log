Python 3.12, torch==2.8.0+cpu, Transformers==4.57.1. Use CPU FP32, eager. Download model.safetensors from pinned revision:
https://huggingface.co/EleutherAI/pythia-410m/resolve/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/model.safetensors
Verify SHA256 3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b.
Verify PRERUN_SHA256SUMS. Run python freeze.py (deterministically recreates frozen.json); python replay.py; python answer_event.py. Exact source prompts/IDs in frozen.json. CPU floating-point parity tolerance given in preregistration. The archive does not contain weights, dependencies, account data or credentials. Independent Dot research, not a published finding.
