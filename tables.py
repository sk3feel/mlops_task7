import csv
import statistics
from pathlib import Path

from benchmark import CASES, save_csv


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def markdown(path, rows):
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        cells = []
        for value in row.values():
            if isinstance(value, float):
                value = f"{value:.3f}"
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("[Условия запуска](../README.md)\n\n" + "\n".join(lines) + "\n")


def main():
    output = Path("results")
    summary = []
    memory = []
    cache = []
    for path in sorted(output.glob("raw_*.csv")):
        name = path.stem[4:]
        raw = read_csv(path)
        groups = read_csv(output / f"groups_{name}.csv")
        for case, prompt, count, parallel in CASES:
            rows = [row for row in raw if row["case"] == case]
            batches = [row for row in groups if row["case"] == case]
            row = {"config": name, "case": case, "input": int(rows[0]["input_tokens"]), "output": count,
                   "parallel": parallel, "requests": len(rows)}
            for key in ["ttft_ms", "tpot_ms", "latency_ms", "tokens_s"]:
                values = [float(item[key]) for item in rows]
                row[key + "_mean"] = statistics.mean(values)
                row[key + "_median"] = statistics.median(values)
            delays = [float(item["latency_ms"]) for item in rows]
            row["latency_p50_ms"] = statistics.median(delays)
            row["latency_p95_ms"] = statistics.quantiles(delays, n=100, method="inclusive")[94]
            speeds = [float(item["throughput_tokens_s"]) for item in batches]
            row["throughput_tokens_s_mean"] = statistics.mean(speeds)
            row["throughput_tokens_s_median"] = statistics.median(speeds)
            summary.append(row)
            if case in ["base", "long_input"]:
                values = [float(item["rss_mb"]) for item in batches]
                memory.append({"config": name, "case": case, "rss_mb_mean": statistics.mean(values),
                               "rss_mb_median": statistics.median(values)})
        for item in read_csv(output / f"cache_{name}.csv"):
            cache.append({"config": name, "repeat": int(item["repeat"]), "ttft_ms": float(item["ttft_ms"]),
                          "latency_ms": float(item["latency_ms"]), "prompt_eval_tokens": int(item["prompt_eval_tokens"]),
                          "cached_tokens": int(item["cached_tokens"]), "prompt_eval_ms": float(item["prompt_eval_ms"])})
    save_csv(output / "summary.csv", summary)
    save_csv(output / "memory.csv", memory)
    save_csv(output / "cache.csv", cache)
    medians = []
    means = []
    for row in summary:
        for stat, target in [("median", medians), ("mean", means)]:
            target.append({"config": row["config"], "case": row["case"], "in": row["input"], "out": row["output"],
                           "parallel": row["parallel"], "TTFT ms": row["ttft_ms_" + stat],
                           "TPOT ms": row["tpot_ms_" + stat], "latency ms": row["latency_ms_" + stat],
                           "tokens/s": row["tokens_s_" + stat], "p50 ms": row["latency_p50_ms"],
                           "p95 ms": row["latency_p95_ms"], "total tokens/s": row["throughput_tokens_s_" + stat]})
    for name, rows in [("summary", medians), ("means", means), ("memory", memory), ("cache", cache)]:
        markdown(output / f"{name}.md", rows)


if __name__ == "__main__":
    main()
