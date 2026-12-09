"""Step 2: run the benchmark. Re-run the same command to resume after an
interruption (Ctrl-C, crash, preemption): finished runs are skipped."""
import argparse
import signal
import sys

from lmbench.config import load_config
from lmbench.logging_utils import setup_logging
from lmbench.runner import plan_jobs, run
from lmbench.store import ResultStore


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--selectors", nargs="*")
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--results-dir")
    ap.add_argument("--device", help="torch device: mps (default) | cuda | cpu | auto")
    ap.add_argument("--dry-run", action="store_true", help="only count jobs")
    a = ap.parse_args()
    cfg = load_config(a.config, {"datasets": a.datasets, "selectors": a.selectors,
                                 "decoders": a.decoders, "seeds": a.seeds,
                                 "results_dir": a.results_dir, "device": a.device})
    log = setup_logging(cfg["results_dir"], "run")
    if a.dry_run:
        jobs = plan_jobs(cfg)
        store = ResultStore(cfg["results_dir"])
        done = sum(store.is_done(**j) for j in jobs)
        log.info("%d jobs planned, %d done, %d remaining", len(jobs), done, len(jobs) - done)
        return
    # turn SIGTERM (e.g. cluster preemption) into a clean KeyboardInterrupt
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        run(cfg)
    except KeyboardInterrupt:
        log.warning("interrupted. All finished runs are saved; re-run the same command to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()
