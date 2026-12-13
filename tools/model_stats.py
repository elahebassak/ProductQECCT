#!/usr/bin/env python
"""Per-decoder, per-code complexity statistics that do not depend on timing:

Neural decoders (from the trained checkpoints in runs/):
  * allocated parameters; ACTIVE parameters = parameters whose gradient is non-zero at the trained weights for a
    batch of syndromes of that noise model (excludes e.g. an output-mixing factor that never left zero, or weights
    that the single-error-type protocol never reaches);
  * FLOPs per decoded syndrome, counted exactly with torch.utils.flop_counter on the forward pass at batch 1 and
    at batch 512 (per codeword); weight footprint in fp32;
  * peak inference memory at batch 1 and at the largest batch measured, read from results/benchmark/<code>.json.
Classical decoders (same noise model, mid-grid p, N syndromes):
  * nnz(H) and the message updates per BP iteration (2 nnz), the measured mean and 95th-percentile number of BP
    iterations, the fraction of syndromes on which OSD ran (BP did not converge) and the size of the GF(2)
    elimination OSD performs (r x n, rank <= min(r, n)); MWPM: n/a (graph algorithm, see latency).
Writes results/model_stats.json and results/model_stats.csv.

  python tools/model_stats.py --codes toric-L4,...,hgp-3600
"""
import os, sys, csv, json, argparse, glob, traceback
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train as T
import eval_classical as ec
from pqecct.codes import get_code
from pqecct.noise import NoiseSampler
from pqecct.models import build_model, count_params

CODES = ["toric-L4", "toric-L6", "toric-L8", "toric-L10", "hgp-400", "hgp-asym", "hgp-625", "hgp-1600", "hgp-3600"]
MIDP = {("toric", "depolarizing"): 0.102941, ("toric", "independent"): 0.054706,
        ("hgp", "depolarizing"): 0.041765, ("hgp", "independent"): 0.041765}
LARGE = ("hgp-1600", "hgp-3600")


def fam(code):
    return "toric" if code.startswith("toric") else "hgp"


def neural_stats(model_name, code_name, noise, et, args, device):
    code = get_code(code_name)
    run = f"{model_name}_{code_name}_{noise}_{et}_N6_d128_s42"
    ck_path = os.path.join(args.runs_root, run, "last.pt" if code_name in LARGE else "best.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        margs = argparse.Namespace(**ck["args"]); source = ck_path
    else:
        margs = T.get_args(["--model", model_name, "--code", code_name, "--noise", noise, "--err_types", et]); ck = None
        source = "untrained (no checkpoint)"
    model = build_model(margs, code).to(device)
    if ck is not None:
        model.load_state_dict(ck["model"])
    out = dict(source=source, params_allocated=count_params(model), weight_mib_fp32=count_params(model) * 4 / 2**20)
    sampler = NoiseSampler(code, noise, et, device=device)
    p = MIDP[(fam(code_name), noise)]
    # active parameters: non-zero gradient at the trained weights
    model.train(); model.zero_grad(set_to_none=True)
    _, _, s_x, s_z = sampler.sample_batch(torch.full((8,), p, device=device), 8)
    logits, g = model(s_x, s_z)
    sel = logits if et == "xz" else logits[:, :code.n]            # the single-error-type protocol reads only the X logits
    (sel.float().sum() + (g.float().sum() if g is not None else 0.0)).backward()
    out["params_active"] = int(sum(p_.numel() for p_ in model.parameters() if p_.grad is not None and bool((p_.grad != 0).any())))
    out["params_inert"] = out["params_allocated"] - out["params_active"]
    model.zero_grad(set_to_none=True); model.eval()
    # FLOPs per decoded syndrome
    with torch.no_grad():
        for B in (1, 512):
            try:
                _, _, s_x, s_z = sampler.sample_batch(torch.full((B,), p, device=device), B)
                with FlopCounterMode(display=False) as fc:
                    model(s_x, s_z)
                out[f"flops_per_codeword_B{B}"] = fc.get_total_flops() / B
            except torch.cuda.OutOfMemoryError:
                out[f"flops_per_codeword_B{B}"] = None; torch.cuda.empty_cache()
    # inference memory from the benchmark files
    bj = os.path.join(args.results, "benchmark", f"{code_name}.json")
    if os.path.exists(bj) and noise == "depolarizing":
        d = json.load(open(bj)); R = d["per_p"].get(str(p)) or next(iter(d["per_p"].values()))
        r = R["neural"].get(model_name, {})
        out["infer_peak_mib_B1"] = r.get("peak_mem_b1_mib")
        th = r.get("throughput", {})
        best = [k for k, v in th.items() if "peak_mem_mib" in v]
        if best:
            k = max(best, key=lambda s: int(s[1:])); out["infer_peak_mib_Bmax"] = th[k]["peak_mem_mib"]; out["infer_Bmax"] = int(k[1:])
    del model; torch.cuda.empty_cache()
    return out


def classical_stats(kind, code_name, noise, et, args):
    code = get_code(code_name); n = code.n
    p = MIDP[(fam(code_name), noise)]
    if kind == "mwpm":
        return dict(note="graph algorithm (blossom); operation count not defined comparably, see latency")
    if kind == "bposd_corr":
        Z_x = np.zeros((code.rx, n), dtype=np.uint8); Z_z = np.zeros((code.rz, n), dtype=np.uint8)
        H = np.block([[Z_x, code.Hx, code.Hx], [code.Hz, Z_z, code.Hz]]).astype(np.uint8)
        mats = [("joint", H, p / 3.0)]
    else:
        p_bit = 2.0 * p / 3.0 if noise == "depolarizing" else p
        mats = [("Hz(X errors)", code.Hz, p_bit)] + ([("Hx(Z errors)", code.Hx, p_bit)] if et == "xz" else [])
    sampler = NoiseSampler(code, noise, et, device="cpu")
    rng = np.random.default_rng(args.seed)
    _, _, s_x, s_z = sampler.sample_batch_numpy(p, args.n, rng)
    s_x = np.asarray(s_x, dtype=np.uint8); s_z = np.asarray(s_z, dtype=np.uint8)
    BpOsd, Bp = ec._import_ldpc()
    out = dict(p=p, n_syndromes=args.n, components=[])
    for name, H, pb in mats:
        r_, n_ = H.shape; nnz = int(H.sum())
        if kind == "bp":
            dec = Bp(H, error_rate=pb, max_iter=args.max_iter, bp_method=args.bp_method, ms_scaling_factor=args.ms_scaling, schedule=args.schedule)
        else:
            dec = BpOsd(H, error_rate=pb, max_iter=args.max_iter, bp_method=args.bp_method, ms_scaling_factor=args.ms_scaling,
                        schedule="serial" if kind == "bposd_corr" else args.schedule, osd_method=args.osd_method, osd_order=args.osd_order)
        iters, osd = [], []
        for i in range(args.n):
            s = np.concatenate([s_x[i], s_z[i]]) if kind == "bposd_corr" else (s_z[i] if name.startswith("Hz") else s_x[i])
            dec.decode(np.ascontiguousarray(s, dtype=np.uint8))
            iters.append(int(dec.iter)); osd.append(0 if bool(dec.converge) else 1)
        iters = np.asarray(iters); osd = np.asarray(osd)
        out["components"].append(dict(matrix=name, rows=r_, cols=n_, nnz=nnz, msg_updates_per_iter=2 * nnz,
                                      bp_iters_mean=float(iters.mean()), bp_iters_p95=float(np.percentile(iters, 95)), bp_iters_max=int(iters.max()),
                                      osd_fraction=float(osd.mean()) if kind != "bp" else None,
                                      msg_updates_mean=float(2 * nnz * iters.mean()),
                                      osd_elimination="%d x %d GF(2), rank<=%d" % (r_, n_, min(r_, n_)) if kind != "bp" else None,
                                      osd_cs_candidates=(args.osd_order + args.osd_order * (args.osd_order - 1) // 2) if kind != "bp" else None))
    out["msg_updates_mean_total"] = float(sum(c["msg_updates_mean"] for c in out["components"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default=",".join(CODES)); ap.add_argument("--runs_root", default="runs"); ap.add_argument("--results", default="results")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max_iter", type=int, default=100); ap.add_argument("--bp_method", default="minimum_sum"); ap.add_argument("--ms_scaling", type=float, default=0.625)
    ap.add_argument("--schedule", default="parallel"); ap.add_argument("--osd_method", default="OSD_CS"); ap.add_argument("--osd_order", type=int, default=10)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = dict(protocol=__doc__.split("  python")[0], torch=torch.__version__, device=str(device), stats={})
    rows = []
    for code_name in args.codes.split(","):
        for noise, et in (("depolarizing", "xz"), ("independent", "x")):
            if code_name in LARGE and noise == "independent":
                continue
            key = f"{code_name}|{noise}"; res["stats"][key] = dict(neural={}, classical={})
            neural = ["product"] if code_name in LARGE else ["product", "qecct", "crossqecct"]
            for m in neural:
                try:
                    r = neural_stats(m, code_name, noise, et, args, device); res["stats"][key]["neural"][m] = r
                    print(f"[{key}] {m:11s} params {r['params_allocated']:>13,} active {r['params_active']:>13,} "
                          f"flops/cw {r.get('flops_per_codeword_B1') or float('nan'):.3e}  infer MiB B1 {r.get('infer_peak_mib_B1')}", flush=True)
                    rows.append(dict(code=code_name, noise=noise, decoder=m, kind="neural", **{k: v for k, v in r.items() if k != "source"}))
                except Exception as e:
                    res["stats"][key]["neural"][m] = dict(error=repr(e)); print(f"[{key}] {m}: {e!r}"); traceback.print_exc()
            classical = (["mwpm", "bposd", "bposd_corr"] if fam(code_name) == "toric" else ["bp", "bposd", "bposd_corr"] if code_name not in LARGE else ["bp", "bposd"])
            if noise == "independent":
                classical = [c for c in classical if c != "bposd_corr"]
            for kind in classical:
                try:
                    r = classical_stats(kind, code_name, noise, et, args); res["stats"][key]["classical"][kind] = r
                    if "components" in r:
                        print(f"[{key}] {kind:11s} " + "; ".join(f"{c['matrix']}: nnz {c['nnz']}, iters {c['bp_iters_mean']:.1f} (p95 {c['bp_iters_p95']:.0f}), OSD {c['osd_fraction']}" for c in r["components"]), flush=True)
                        rows.append(dict(code=code_name, noise=noise, decoder=kind, kind="classical", msg_updates_mean_total=r["msg_updates_mean_total"],
                                         bp_iters_mean=np.mean([c["bp_iters_mean"] for c in r["components"]]), osd_fraction=r["components"][0]["osd_fraction"]))
                except Exception as e:
                    res["stats"][key]["classical"][kind] = dict(error=repr(e)); print(f"[{key}] {kind}: {e!r}"); traceback.print_exc()
    os.makedirs(args.results, exist_ok=True)
    json.dump(res, open(os.path.join(args.results, "model_stats.json"), "w"), indent=1)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("code", "noise", "decoder", "kind"), k))
    with open(os.path.join(args.results, "model_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("wrote results/model_stats.json / .csv")


if __name__ == "__main__":
    main()
