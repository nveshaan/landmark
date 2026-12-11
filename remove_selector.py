"""Remove (or rename) all results of a selector so it can be re-run cleanly.

Delete:  rows in results.jsonl / errors.jsonl / certificates.jsonl and cached
         landmark sets in selections/ are removed, so the next run recomputes them.
Rename:  --rename-to NEW keeps the results but files them under a new selector
         name. Example: your existing 'clags' results were produced with
         balance=True everywhere, i.e. exactly the ablation 'clags_bal', so
           python remove_selector.py --selectors clags --rename-to clags_bal
         keeps them as the ablation and frees the name 'clags' for the new run.
A timestamped backup of every modified .jsonl file is written first.

usage:
  python remove_selector.py --results-dir results --selectors clags --dry-run
  python remove_selector.py --results-dir results --selectors clags
  python remove_selector.py --results-dir results --selectors clags --rename-to clags_bal
"""
import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--selectors", nargs="+", required=True)
    ap.add_argument("--rename-to", help="rename instead of delete (only with one selector)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.rename_to and len(a.selectors) != 1:
        ap.error("--rename-to needs exactly one selector")
    res = Path(a.results_dir)
    drop = set(a.selectors)
    verb = f"renaming to '{a.rename_to}'" if a.rename_to else "removing"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for name in ("results.jsonl", "errors.jsonl", "certificates.jsonl"):
        path = res / name
        if not path.exists():
            continue
        out, hit = [], 0
        for line in open(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue                     # drop truncated lines
            if row.get("selector") in drop:
                hit += 1
                if not a.rename_to:
                    continue
                row["selector"] = a.rename_to
                line = json.dumps(row) + "\n"
            out.append(line)
        print(f"{name}: {verb} {hit} rows ({len(out)} rows after)")
        if not a.dry_run and hit:
            shutil.copy2(path, path.with_name(f"{name}.bak_{stamp}"))
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as fh:
                fh.writelines(out)
            os.replace(tmp, path)

    sel_dir = res / "selections"
    files = [f for f in sel_dir.glob("*")
             if len(f.name.split("__")) > 3 and f.name.split("__")[3] in drop] if sel_dir.exists() else []
    print(f"selections/: {verb} {len(files)} cached files")
    if not a.dry_run:
        for f in files:
            if a.rename_to:
                parts = f.name.split("__")
                parts[3] = a.rename_to
                f.rename(f.with_name("__".join(parts)))
            else:
                f.unlink()
    print("dry run, nothing changed" if a.dry_run else "done")


if __name__ == "__main__":
    main()
