#!/usr/bin/env python
"""Rebuild <run>/history.json from <run>/log.txt.

Runs trained in several chained SLURM jobs with an older train.py kept only the epochs of their last job in
history.json (train.py now reloads the earlier epochs on resume). The per-epoch line that train.py logs holds
everything history.json records, so the full history can be recovered from the log:

    python tools/history_from_log.py runs/product_hgp-625_depolarizing_xz_N6_d128_s42 [more run dirs ...]
    python tools/history_from_log.py runs/*            # every run; --dry_run only reports

If an epoch appears more than once (a job that was killed and re-run it), the last occurrence wins.
"""
import argparse, json, os, re, sys

NUM = r"([-+0-9.eEinfa]+)"
EPOCH = re.compile(r"Epoch (\d+)/\d+ .*?loss=" + NUM + r".*?train LER=" + NUM + r" LER_strict=" + NUM + r" BER=" + NUM)
MIX = re.compile(r"mix\|A\|=" + NUM + r" \|B-I\|=" + NUM + r"(?: gradA=" + NUM + r" gradB=" + NUM + r")?")


def parse(log_path):
    hist = {}
    with open(log_path, errors="replace") as fh:
        for line in fh:
            m = EPOCH.search(line)
            if not m:
                continue
            ep = int(m.group(1))
            h = dict(epoch=ep, loss=float(m.group(2)), ler=float(m.group(3)), ler_strict=float(m.group(4)), ber=float(m.group(5)))
            mx = MIX.search(line)
            if mx:
                h["mix_A_norm"] = float(mx.group(1)); h["mix_B_minus_I_norm"] = float(mx.group(2))
                if mx.group(3) is not None:
                    h["mix_gradA"] = float(mx.group(3)); h["mix_gradB"] = float(mx.group(4))
            hist[ep] = h
    return [hist[e] for e in sorted(hist)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--log", default="log.txt")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    for run in a.runs:
        log = os.path.join(run, a.log)
        if not os.path.isfile(log):
            continue
        hist = parse(log)
        if not hist:
            print(f"{run}: no epoch lines in {a.log}", file=sys.stderr); continue
        out = os.path.join(run, "history.json")
        old = 0
        if os.path.exists(out):
            try:
                old = len(json.load(open(out)))
            except (OSError, ValueError):
                old = -1
        eps = [h["epoch"] for h in hist]
        missing = sorted(set(range(1, max(eps) + 1)) - set(eps))
        msg = f"{run}: {len(hist)} epochs from the log (history.json had {old})" + (f"; missing epochs {missing[:10]}" if missing else "")
        if not a.dry_run and len(hist) >= max(old, 0):
            json.dump(hist, open(out, "w"))
            msg += " -> written"
        print(msg)


if __name__ == "__main__":
    main()
