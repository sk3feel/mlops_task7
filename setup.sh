set -eu
cd "$(dirname "$0")"
mkdir -p .tools/llama .tools/cuda .tools/compat models
base=https://github.com/ggml-org/llama.cpp/releases/download/b11000

if [ ! -f .tools/llama/llama-b11000/llama-server ]
then
    curl -fL --retry 3 "$base/llama-b11000-bin-ubuntu-cuda-12.8-x64.tar.gz" -o .tools/llama.tar.gz
    tar -xzf .tools/llama.tar.gz -C .tools/llama
fi

if [ ! -f .tools/compat/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 ]
then
    curl -fL --retry 3 https://archive.ubuntu.com/ubuntu/pool/main/g/glibc/libc6_2.39-0ubuntu8.12_amd64.deb -o .tools/libc.deb
    dpkg-deb -x .tools/libc.deb .tools/compat
fi

if [ ! -f .tools/compat/usr/lib/x86_64-linux-gnu/libstdc++.so.6 ]
then
    curl -fL --retry 3 'https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-14/libstdc++6_14.2.0-4ubuntu2~24.04.1_amd64.deb' -o .tools/libstdc.deb
    dpkg-deb -x .tools/libstdc.deb .tools/compat
fi

if [ ! -f .tools/cuda/libcublas.so.12 ]
then
    curl -fL --retry 3 "$base/cudart-llama-b11000-bin-ubuntu-cuda-12.8-x64.tar.gz" -o .tools/cuda.tar.gz
    tar -xzf .tools/cuda.tar.gz -C .tools/cuda --strip-components=1
fi

cp .tools/compat/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 .tools/llama/llama-b11000/ld-linux-x86-64.so.2

base=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67
for quant in q4_k_m q8_0
do
    file=models/qwen2.5-0.5b-instruct-$quant.gguf
    if [ ! -f "$file" ]
    then
        curl -fL --retry 3 "$base/qwen2.5-0.5b-instruct-$quant.gguf" -o "$file.part"
        mv "$file.part" "$file"
    fi
done
