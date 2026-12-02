import argparse
import csv
import json
import os
import platform
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

URL = "http://127.0.0.1:8097"
CONFIGS = {"cpu_q4": ("q4_k_m", 0), "gpu_q4": ("q4_k_m", 99), "gpu_q8": ("q8_0", 99)}
CASES = [("base", "short", 128, 1), ("long_input", "long", 128, 1), ("long_output", "short", 512, 1),
         ("parallel_2", "short", 128, 2), ("parallel_3", "short", 128, 3)]


def post(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(URL + path, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def request(tokens, count, slot, cache=False, barrier=None):
    data = {"prompt": tokens, "n_predict": count, "temperature": 0, "seed": 42, "stream": True,
            "ignore_eos": True, "cache_prompt": cache, "id_slot": slot, "return_tokens": True}
    req = urllib.request.Request(URL + "/completion", data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    first = None
    last = None
    seen = 0
    final = None
    if barrier is not None:
        barrier.wait()
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            now = time.perf_counter()
            if not line.startswith(b"data: "):
                continue
            item = json.loads(line[6:])
            if item["stop"]:
                final = item
                continue
            ids = item["tokens"]
            if ids:
                if first is None:
                    first = now
                last = now
                seen += len(ids)
    finish = time.perf_counter()
    assert seen == count and not final["truncated"]
    timings = final["timings"]
    if not cache:
        assert timings["cache_n"] == 0
    return {"input_tokens": len(tokens), "output_tokens": seen, "ttft_ms": (first - start) * 1000,
            "tpot_ms": (last - first) * 1000 / (seen - 1), "latency_ms": (finish - start) * 1000,
            "tokens_s": (seen - 1) / (last - first),
            "prompt_eval_tokens": timings["prompt_n"], "prompt_eval_ms": timings["prompt_ms"],
            "decode_ms": timings["predicted_ms"], "cached_tokens": timings["cache_n"],
            "start": start, "finish": finish}


def rss(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024


def measure(pid, tokens, count, parallel, cache=False):
    barrier = threading.Barrier(parallel)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        tasks = []
        for slot in range(parallel):
            tasks.append(pool.submit(request, tokens, count, slot, cache, barrier))
        rows = []
        for task in tasks:
            rows.append(task.result())
    duration = max(row["finish"] for row in rows) - min(row["start"] for row in rows)
    total = sum(row["output_tokens"] for row in rows)
    for row in rows:
        del row["start"]
        del row["finish"]
    return rows, {"parallel": parallel, "duration_s": duration, "throughput_tokens_s": total / duration,
                  "rss_mb": rss(pid)}


def start_server(name, output):
    quant, layers = CONFIGS[name]
    model = f"models/qwen2.5-0.5b-instruct-{quant}.gguf"
    slots = output / "logs" / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    args = ["bash", "run_server.sh", "-m", model, "--host", "127.0.0.1", "--port", "8097", "-c", "12288",
            "-np", "3", "-ngl", str(layers), "-t", "8", "-tb", "8", "-b", "512", "-ub", "512",
            "-fa", "off", "-ctk", "f16", "-ctv", "f16", "--no-webui", "--slot-save-path", str(slots)]
    env = os.environ.copy()
    if layers == 0:
        args += ["--device", "none"]
        env["CUDA_VISIBLE_DEVICES"] = ""
    log_path = output / "logs" / f"{name}.log"
    log = log_path.open("w")
    proc = subprocess.Popen(args, stdout=log, stderr=log, env=env)
    return proc, log, {"name": name, "model": model, "command": args}


def wait_server(proc):
    for _ in range(300):
        assert proc.poll() is None, "See results/logs"
        try:
            with urllib.request.urlopen(URL + "/health", timeout=1):
                return
        except urllib.error.URLError:
            time.sleep(0.2)
    raise TimeoutError("llama-server")


def system_info():
    data = {"time": datetime.now().astimezone().isoformat(), "os": platform.platform(), "python": platform.python_version()}
    for key, args in [("cpu", ["lscpu"]), ("ram", ["free", "-b"]), ("gpu", ["nvidia-smi"])]:
        result = subprocess.run(args, capture_output=True, text=True)
        data[key] = result.stdout + result.stderr
    return data


def run(name, repeats, output):
    proc, log, info = start_server(name, output)
    rows = []
    groups = []
    try:
        wait_server(proc)
        data = json.loads(Path("prompts/tokens.json").read_text())
        request(data["short"], 16, 0)
        info["time"] = datetime.now().astimezone().isoformat()
        info["version"] = subprocess.check_output(["bash", "run_server.sh", "--version"], stderr=subprocess.STDOUT).decode()
        save_json(output / f"{name}.json", info)
        for case, prompt, count, parallel in CASES:
            for repeat in range(1, repeats + 1):
                batch, group = measure(proc.pid, data[prompt], count, parallel)
                tags = {"config": name, "case": case, "repeat": repeat}
                for slot, row in enumerate(batch):
                    rows.append({**tags, "slot": slot, **row})
                groups.append({**tags, **group})
            save_csv(output / f"raw_{name}.csv", rows)
            save_csv(output / f"groups_{name}.csv", groups)
            print(name, case, "done", flush=True)
        post("/slots/0?action=erase", {})
        cache_rows = []
        for repeat in range(1, 4):
            batch, group = measure(proc.pid, data["long"], 128, 1, True)
            cache_rows.append({"config": name, "repeat": repeat, **batch[0]})
            print(name, "cache", repeat, f"TTFT {batch[0]['ttft_ms']:.1f} ms", flush=True)
        save_csv(output / f"cache_{name}.csv", cache_rows)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least 3 repeats are required")
    output = Path("results")
    (output / "logs").mkdir(parents=True, exist_ok=True)
    for name in args.configs:
        save_json(output / f"system_{name}.json", system_info())
        run(name, args.repeats, output)
    subprocess.run(["python3", "tables.py"], check=True)


if __name__ == "__main__":
    main()
