"""Walk Benchmark/ and merge all results.tsv into summary.tsv + print markdown table."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADER = "model\tN\tval_rel_l2\tspeedup\tfom_seconds\tinf_seconds\tn_params\tstatus\tdescription\tpath\n"


def main():
    rows = []
    for tsv in sorted(ROOT.rglob("results.tsv")):
        if tsv.parent == ROOT:
            continue
        rel = tsv.relative_to(ROOT).parent
        with open(tsv) as f:
            lines = f.readlines()
        if len(lines) >= 2:
            rows.append(lines[1].rstrip("\n") + f"\t{rel}\n")

    out = ROOT / "summary.tsv"
    with open(out, "w") as f:
        f.write(HEADER)
        f.writelines(rows)
    print(f"Wrote {out} ({len(rows)} rows)")

    print("\n| PDE | N | Model | val_rel_l2 | speedup | fom_s | inf_s | n_params | status |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fields = r.rstrip("\n").split("\t")
        path = fields[-1]
        pde = path.split("/")[0]
        print(f"| {pde} | {fields[1]} | {fields[0]} | {fields[2]} | {fields[3]}x | "
              f"{fields[4]} | {fields[5]} | {fields[6]} | {fields[7]} |")


if __name__ == "__main__":
    main()
