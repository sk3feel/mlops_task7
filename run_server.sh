set -eu
root=$(cd "$(dirname "$0")" && pwd)
server="$root/.tools/llama/llama-b11000"
loader="$server/ld-linux-x86-64.so.2"
libs="$root/.tools/compat/usr/lib/x86_64-linux-gnu:$server:$root/.tools/cuda"

exec "$loader" --library-path "$libs" "$server/llama-server" "$@"
