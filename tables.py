import csv
import statistics
from pathlib import Path

from benchmark import CASES, save_csv


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def save_markdown(path, rows):
    columns = list(rows[0])
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]

    for row in rows:
        cells = []
        for value in row.values():
            if isinstance(value, float):
                value = f"{value:.3f}"
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    text = "[Условия запуска](../README.md)\n\n" + "\n".join(lines) + "\n"
    path.write_text(text)


def build_summary(name, raw, groups):
    summary = []
    for case_name, case in CASES.items():
        rows = [row for row in raw if row["case"] == case_name]
        batches = [row for row in groups if row["case"] == case_name]

        stats = {
            "config": name,
            "case": case_name,
            "input": int(rows[0]["input_tokens"]),
            "output": case["tokens"],
            "parallel": case["parallel"],
            "requests": len(rows),
        }
        for metric in ["ttft_ms", "tpot_ms", "latency_ms", "tokens_s"]:
            values = [float(row[metric]) for row in rows]
            stats[f"{metric}_mean"] = statistics.mean(values)
            stats[f"{metric}_median"] = statistics.median(values)

        delays = [float(row["latency_ms"]) for row in rows]
        speeds = [float(row["throughput_tokens_s"]) for row in batches]
        stats["latency_p50_ms"] = statistics.median(delays)
        stats["latency_p95_ms"] = statistics.quantiles(delays, n=100, method="inclusive")[94]
        stats["throughput_tokens_s_mean"] = statistics.mean(speeds)
        stats["throughput_tokens_s_median"] = statistics.median(speeds)
        summary.append(stats)
    return summary


def build_memory(name, groups):
    rows = []
    for case in ["base", "long_input"]:
        values = [float(row["rss_mb"]) for row in groups if row["case"] == case]
        rows.append({
            "config": name,
            "case": case,
            "rss_mb_mean": statistics.mean(values),
            "rss_mb_median": statistics.median(values),
        })
    return rows


def build_cache(name, raw):
    rows = []
    for row in raw:
        rows.append({
            "config": name,
            "repeat": int(row["repeat"]),
            "ttft_ms": float(row["ttft_ms"]),
            "latency_ms": float(row["latency_ms"]),
            "prompt_eval_tokens": int(row["prompt_eval_tokens"]),
            "cached_tokens": int(row["cached_tokens"]),
            "prompt_eval_ms": float(row["prompt_eval_ms"]),
        })
    return rows


def table_view(summary, stat):
    rows = []
    for row in summary:
        rows.append({
            "config": row["config"],
            "case": row["case"],
            "in": row["input"],
            "out": row["output"],
            "parallel": row["parallel"],
            "TTFT ms": row[f"ttft_ms_{stat}"],
            "TPOT ms": row[f"tpot_ms_{stat}"],
            "latency ms": row[f"latency_ms_{stat}"],
            "tokens/s": row[f"tokens_s_{stat}"],
            "p50 ms": row["latency_p50_ms"],
            "p95 ms": row["latency_p95_ms"],
            "total tokens/s": row[f"throughput_tokens_s_{stat}"],
        })
    return rows


def main():
    output = Path("results")
    summary = []
    memory = []
    cache = []

    for path in sorted(output.glob("raw_*.csv")):
        name = path.stem.removeprefix("raw_")
        raw = read_csv(path)
        groups = read_csv(output / f"groups_{name}.csv")
        cached = read_csv(output / f"cache_{name}.csv")

        summary.extend(build_summary(name, raw, groups))
        memory.extend(build_memory(name, groups))
        cache.extend(build_cache(name, cached))

    save_csv(output / "summary.csv", summary)
    save_csv(output / "memory.csv", memory)
    save_csv(output / "cache.csv", cache)

    save_markdown(output / "summary.md", table_view(summary, "median"))
    save_markdown(output / "means.md", table_view(summary, "mean"))
    save_markdown(output / "memory.md", memory)
    save_markdown(output / "cache.md", cache)


if __name__ == "__main__":
    main()
