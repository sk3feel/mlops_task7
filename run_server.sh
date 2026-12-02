set -eu
root=$(cd "$(dirname "$0")" && pwd)
libs="$root/.tools/compat/usr/lib/x86_64-linux-gnu:$root/.tools/llama/llama-b11000:$root/.tools/cuda"
exec "$root/.tools/llama/llama-b11000/ld-linux-x86-64.so.2" --library-path "$libs" "$root/.tools/llama/llama-b11000/llama-server" "$@"
