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

CONFIGS = {
    "cpu_q4": ("q4_k_m", 0),
    "gpu_q4": ("q4_k_m", 99),
    "gpu_q8": ("q8_0", 99),
}

CASES = {
    "base": {"prompt": "short", "tokens": 128, "parallel": 1},
    "long_input": {"prompt": "long", "tokens": 128, "parallel": 1},
    "long_output": {"prompt": "short", "tokens": 512, "parallel": 1},
    "parallel_2": {"prompt": "short", "tokens": 128, "parallel": 2},
    "parallel_3": {"prompt": "short", "tokens": 128, "parallel": 3},
}


def save_json(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text(text + "\n")


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def send_request(prompt, tokens, slot, cache=False, barrier=None):
    data = {
        "prompt": prompt,
        "n_predict": tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "ignore_eos": True,
        "cache_prompt": cache,
        "id_slot": slot,
        "return_tokens": True,
    }
    body = json.dumps(data).encode()
    headers = {"Content-Type": "application/json"}
    request = urllib.request.Request(URL + "/completion", data=body, headers=headers)

    first_time = None
    last_time = None
    token_count = 0
    result = None

    if barrier is not None:
        barrier.wait()
    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            now = time.perf_counter()
            if not line.startswith(b"data: "):
                continue

            item = json.loads(line[6:])
            if item["stop"]:
                result = item
                continue

            if item["tokens"]:
                if first_time is None:
                    first_time = now
                last_time = now
                token_count += len(item["tokens"])

    finish = time.perf_counter()
    assert token_count == tokens and not result["truncated"]
    timings = result["timings"]
    if not cache:
        assert timings["cache_n"] == 0

    ttft = (first_time - start) * 1000
    tpot = (last_time - first_time) * 1000 / (token_count - 1)
    latency = (finish - start) * 1000
    speed = (token_count - 1) / (last_time - first_time)

    return {
        "input_tokens": len(prompt),
        "output_tokens": token_count,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "latency_ms": latency,
        "tokens_s": speed,
        "prompt_eval_tokens": timings["prompt_n"],
        "prompt_eval_ms": timings["prompt_ms"],
        "decode_ms": timings["predicted_ms"],
        "cached_tokens": timings["cache_n"],
        "start": start,
        "finish": finish,
    }


def read_rss(pid):
    text = Path(f"/proc/{pid}/status").read_text()
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024


def run_batch(pid, prompt, tokens, parallel, cache=False):
    barrier = threading.Barrier(parallel)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        tasks = []
        for slot in range(parallel):
            task = pool.submit(send_request, prompt, tokens, slot, cache, barrier)
            tasks.append(task)
        rows = [task.result() for task in tasks]

    start = min(row["start"] for row in rows)
    finish = max(row["finish"] for row in rows)
    duration = finish - start
    total_tokens = sum(row["output_tokens"] for row in rows)

    for row in rows:
        del row["start"]
        del row["finish"]

    group = {
        "parallel": parallel,
        "duration_s": duration,
        "throughput_tokens_s": total_tokens / duration,
        "rss_mb": read_rss(pid),
    }
    return rows, group


def start_server(name, output):
    quant, layers = CONFIGS[name]
    model = f"models/qwen2.5-0.5b-instruct-{quant}.gguf"
    slots = output / "logs" / "slots"
    slots.mkdir(parents=True, exist_ok=True)

    command = [
        "bash", "run_server.sh", "-m", model,
        "--host", "127.0.0.1", "--port", "8097",
        "-c", "12288", "-np", "3", "-ngl", str(layers),
        "-t", "8", "-tb", "8", "-b", "512", "-ub", "512",
        "-fa", "off", "-ctk", "f16", "-ctv", "f16",
        "--no-webui", "--slot-save-path", str(slots),
    ]
    env = os.environ.copy()
    if layers == 0:
        command += ["--device", "none"]
        env["CUDA_VISIBLE_DEVICES"] = ""

    log = (output / "logs" / f"{name}.log").open("w")
    process = subprocess.Popen(command, stdout=log, stderr=log, env=env)
    info = {"name": name, "model": model, "command": command}
    return process, log, info


def wait_server(process):
    for _ in range(300):
        assert process.poll() is None, "See results/logs"
        try:
            with urllib.request.urlopen(URL + "/health", timeout=1):
                return
        except urllib.error.URLError:
            time.sleep(0.2)
    raise TimeoutError("llama-server")


def system_info():
    data = {
        "time": datetime.now().astimezone().isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
    }
    commands = {"cpu": ["lscpu"], "ram": ["free", "-b"], "gpu": ["nvidia-smi"]}
    for name, command in commands.items():
        result = subprocess.run(command, capture_output=True, text=True)
        data[name] = result.stdout + result.stderr
    return data


def run_cases(process, name, prompts, repeats, output):
    rows = []
    groups = []
    for case_name, case in CASES.items():
        prompt = prompts[case["prompt"]]
        for repeat in range(1, repeats + 1):
            batch, group = run_batch(process.pid, prompt, case["tokens"], case["parallel"])
            tags = {"config": name, "case": case_name, "repeat": repeat}
            for slot, row in enumerate(batch):
                rows.append({**tags, "slot": slot, **row})
            groups.append({**tags, **group})

        save_csv(output / f"raw_{name}.csv", rows)
        save_csv(output / f"groups_{name}.csv", groups)
        print(name, case_name, "done", flush=True)


def run_cache(process, name, prompt, output):
    headers = {"Content-Type": "application/json"}
    request = urllib.request.Request(URL + "/slots/0?action=erase", data=b"{}", headers=headers)
    with urllib.request.urlopen(request, timeout=600) as response:
        response.read()

    rows = []
    for repeat in range(1, 4):
        batch, _ = run_batch(process.pid, prompt, 128, 1, cache=True)
        row = batch[0]
        rows.append({"config": name, "repeat": repeat, **row})
        print(name, "cache", repeat, f"TTFT {row['ttft_ms']:.1f} ms", flush=True)
    save_csv(output / f"cache_{name}.csv", rows)


def run_config(name, repeats, output):
    process, log, info = start_server(name, output)
    try:
        wait_server(process)
        prompts = json.loads(Path("prompts/tokens.json").read_text())
        send_request(prompts["short"], 16, 0)

        info["time"] = datetime.now().astimezone().isoformat()
        version = subprocess.check_output(["bash", "run_server.sh", "--version"], stderr=subprocess.STDOUT)
        info["version"] = version.decode()
        save_json(output / f"{name}.json", info)

        run_cases(process, name, prompts, repeats, output)
        run_cache(process, name, prompts["long"], output)
    finally:
        process.terminate()
        process.wait(timeout=30)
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
        run_config(name, args.repeats, output)
    subprocess.run(["python3", "tables.py"], check=True)


if __name__ == "__main__":
    main()
