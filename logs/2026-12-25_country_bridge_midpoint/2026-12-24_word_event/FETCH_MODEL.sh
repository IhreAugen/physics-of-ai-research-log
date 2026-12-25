#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=7ae557604adf67be50417f59c2c2f167def9a775
base="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$rev"
mkdir -p model
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json; do
  curl --fail --location --retry 2 "$base/$f" -o "model/$f"
done
sha256sum -c MODEL_SHA256SUMS
