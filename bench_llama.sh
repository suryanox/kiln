#!/usr/bin/env bash
# Benchmark llama.cpp on the same GPU and model as Kiln (f32 weights).
# Run from the repo folder in Colab: bash bench_llama.sh
set -e

if [ ! -d /content/llama.cpp ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
fi

cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# only 2 compile jobs at once: more runs Colab out of memory
cmake --build /content/llama.cpp/build -j 2 --target llama-bench

# download the model and convert it to llama.cpp's format, keeping f32
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='/content/smollm2', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"
pip install -q sentencepiece
python /content/llama.cpp/convert_hf_to_gguf.py /content/smollm2 --outtype f32 --outfile /content/smollm2-f32.gguf

# 8 prompt tokens, 40 generated tokens, everything on the GPU, 5 repeats
/content/llama.cpp/build/bin/llama-bench -m /content/smollm2-f32.gguf -ngl 99 -p 8 -n 40 -r 5

git -C /content/llama.cpp log -1 --format='llama.cpp commit: %h'
