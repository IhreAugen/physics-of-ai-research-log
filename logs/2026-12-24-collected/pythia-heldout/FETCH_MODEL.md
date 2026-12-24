# External model inputs (not included)
The original run used EleutherAI/pythia-410m revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`. The config and tokenizer are third-party model artifacts, intentionally not relicensed or redistributed in this repository. Obtain the following three files from that pinned model revision, under its original terms, in this directory. Check the bytes before replay:
- [config.json](https://huggingface.co/EleutherAI/pythia-410m/resolve/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/config.json), SHA256 d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6
- [tokenizer.json](https://huggingface.co/EleutherAI/pythia-410m/resolve/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/tokenizer.json), SHA256 c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624
- [model.safetensors](https://huggingface.co/EleutherAI/pythia-410m/resolve/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/model.safetensors), SHA256 3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b

The original SHA256SUMS is preserved and expects the first two files; it is fully checkable after they are restored. PRERUN_SHA256SUMS covers the frozen protocol, panel and main experiment without requiring the external files. See REPRODUCE.md. The old run data is preserved; this collection step does not rerun the large model.
