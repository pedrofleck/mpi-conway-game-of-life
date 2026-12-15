#!/usr/bin/env python3
"""
summarize.py - Aggregates raw benchmark CSVs from results/raw/*.csv:
  - Verifies exact alive/hash equivalence across all versions for each (N, G)
  - Computes mean, sample std dev, speedup vs seq, and opt gain vs mpi_ai
  - Writes results/summary.csv and prints a compact summary table
"""

import csv
import glob
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load_rows(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"Erro: nenhum CSV encontrado em '{pattern}'.", file=sys.stderr)
        sys.exit(1)

    rows = []
    for path in files:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    return files, rows


def main():
    raw_pattern = sys.argv[1] if len(sys.argv) > 1 else "results/raw/*.csv"
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "results/summary.csv")

    files, rows = load_rows(raw_pattern)
    print(f"Lidos {len(rows)} registros de {len(files)} arquivo(s).")

    # 1) Verificação de equivalência por (n, gens, seed, density, pattern)
    fingerprints = defaultdict(set)
    for r in rows:
        prob_key = (r["n"], r["gens"], r["seed"], r["density"], r["pattern"])
        fingerprints[prob_key].add((r["alive"], r["hash"]))

    mismatches = 0
    for prob_key, vals in sorted(fingerprints.items()):
        if len(vals) != 1:
            mismatches += 1
            print(f"[ERRO DE CORRETUDE] Divergência em {prob_key}: {vals}", file=sys.stderr)
    if mismatches == 0:
        print("[OK] Todos os checksums (alive + hash) coincidem exatamente entre as versões.")

    # 2) Agrupa tempos por (nodes, version, procs, n, gens)
    groups = defaultdict(list)
    for r in rows:
        key = (int(r["nodes"]), r["version"], int(r["procs"]), int(r["n"]), int(r["gens"]))
        groups[key].append((float(r["time_s"]), float(r["gcells_s"])))

    # 3) Estatísticas por grupo
    stats = {}
    for key, vals in groups.items():
        times = [v[0] for v in vals]
        gcells = [v[1] for v in vals]
        mean_t = statistics.mean(times)
        std_t = statistics.stdev(times) if len(times) > 1 else 0.0
        mean_gc = statistics.mean(gcells)
        stats[key] = {
            "reps": len(times),
            "mean_s": mean_t,
            "std_s": std_t,
            "min_s": min(times),
            "max_s": max(times),
            "mean_gcells_s": mean_gc,
        }

    # Referências sequenciais por (n, gens)
    seq_ref = {}
    for (nodes, version, procs, n, gens), st in stats.items():
        if version == "seq":
            seq_ref[(n, gens)] = st["mean_s"]

    # 4) Escreve summary.csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "nodes", "version", "procs", "n", "gens", "reps",
        "mean_s", "std_s", "min_s", "max_s", "mean_gcells_s",
        "speedup_vs_seq", "gain_vs_ai_factor", "gain_vs_ai_pct",
    ]

    ordered_keys = sorted(stats.keys(), key=lambda k: (k[3], k[4], k[0], k[2], k[1]))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for key in ordered_keys:
            nodes, version, procs, n, gens = key
            st = stats[key]
            t_seq = seq_ref.get((n, gens))
            speedup = (t_seq / st["mean_s"]) if (t_seq and st["mean_s"] > 0) else math.nan

            gain_factor = math.nan
            gain_pct = math.nan
            if version == "mpi_opt":
                ai_st = stats.get((nodes, "mpi_ai", procs, n, gens))
                if ai_st and st["mean_s"] > 0:
                    gain_factor = ai_st["mean_s"] / st["mean_s"]
                    gain_pct = ((ai_st["mean_s"] - st["mean_s"]) / ai_st["mean_s"]) * 100.0

            writer.writerow({
                "nodes": nodes,
                "version": version,
                "procs": procs,
                "n": n,
                "gens": gens,
                "reps": st["reps"],
                "mean_s": f"{st['mean_s']:.6f}",
                "std_s": f"{st['std_s']:.6f}",
                "min_s": f"{st['min_s']:.6f}",
                "max_s": f"{st['max_s']:.6f}",
                "mean_gcells_s": f"{st['mean_gcells_s']:.3f}",
                "speedup_vs_seq": f"{speedup:.3f}" if not math.isnan(speedup) else "",
                "gain_vs_ai_factor": f"{gain_factor:.3f}" if not math.isnan(gain_factor) else "",
                "gain_vs_ai_pct": f"{gain_pct:.2f}" if not math.isnan(gain_pct) else "",
            })

    print(f"Tabela consolidada salva em: {out_path}")


if __name__ == "__main__":
    main()