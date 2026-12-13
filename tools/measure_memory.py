#!/usr/bin/env python
"""Peak inference memory of the neural decoders, decomposed and measured in an isolated process per configuration.

For each (code, model, batch size) a fresh Python process (so no allocator state leaks between measurements) reports
  weights_mib        parameters in fp32 (allocated after model.to(device))
  inputs_mib         the batch of syndromes on the device
  workspace_mib      memory the caching allocator retains after a first warm-up forward, beyond weights + inputs
                     (cuBLAS / attention-kernel workspaces); it is part of what a deployment needs
  activation_mib     peak increase during a second forward (allocated peak minus the level just before the forward)
  peak_allocated_mib torch.cuda.max_memory_allocated during that forward  (= the deployment peak)
  peak_reserved_mib  torch.cuda.max_memory_reserved  during that forward  (what the allocator took from the driver)
Batch sizes: 1 and --batch (512; 128 on the two large codes). Writes results/memory.json and results/memory.csv.

  python tools/measure_memory.py
"""
import os, sys, json, csv, argparse, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODES = ["toric-L4", "toric-L6", "toric-L8", "toric-L10", "hgp-400", "hgp-asym", "hgp-625", "hgp-1600", "hgp-3600"]
LARGE = ("hgp-1600", "hgp-3600")

CHILD = r'''
import sys, json, argparse, torch
sys.path.insert(0, %r)
from pqecct.codes import get_code
from pqecct.models import build_model, count_params
from pqecct.noise import NoiseSampler
model_name, code_name, B, runs_root = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
import os
dev = torch.device("cuda")
code = get_code(code_name)
ck_name = "last.pt" if code_name in ("hgp-1600", "hgp-3600") else "best.pt"
path = os.path.join(runs_root, f"{model_name}_{code_name}_depolarizing_xz_N6_d128_s42", ck_name)
MiB = 2**20
out = dict(model=model_name, code=code_name, B=B)
try:
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False); margs = argparse.Namespace(**ck["args"]); out["source"] = path
    else:
        import train as T
        margs = T.get_args(["--model", model_name, "--code", code_name, "--noise", "depolarizing", "--err_types", "xz"]); ck = None; out["source"] = "untrained"
    torch.cuda.synchronize(); base0 = torch.cuda.memory_allocated()
    model = build_model(margs, code).to(dev).eval()
    if ck is not None:
        model.load_state_dict(ck["model"])
    torch.cuda.synchronize(); out["weights_mib"] = (torch.cuda.memory_allocated() - base0) / MiB
    out["params"] = count_params(model)
    sampler = NoiseSampler(code, "depolarizing", "xz", device=dev)
    a1 = torch.cuda.memory_allocated()
    _, _, s_x, s_z = sampler.sample_batch(torch.full((B,), 0.04, device=dev), B)
    torch.cuda.synchronize(); out["inputs_mib"] = (torch.cuda.memory_allocated() - a1) / MiB
    with torch.no_grad():
        logits, _ = model(s_x, s_z); corr = logits > 0; torch.cuda.synchronize()      # warm-up: kernels allocate their workspaces
        del logits, corr
        torch.cuda.synchronize()
        level = torch.cuda.memory_allocated()
        out["workspace_mib"] = (level - base0) / MiB - out["weights_mib"] - out["inputs_mib"]
        torch.cuda.reset_peak_memory_stats()
        logits, _ = model(s_x, s_z); corr = logits > 0; torch.cuda.synchronize()
        out["activation_mib"] = (torch.cuda.max_memory_allocated() - level) / MiB
        out["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / MiB
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MiB
        out["gpu"] = torch.cuda.get_device_name(0); out["torch"] = torch.__version__
except torch.cuda.OutOfMemoryError:
    out["error"] = "OOM"
except Exception as e:
    out["error"] = repr(e)
print("@@" + json.dumps(out))
''' % ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default=",".join(CODES)); ap.add_argument("--models", default="product,qecct,crossqecct")
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--runs_root", default="runs"); ap.add_argument("--out", default="results/memory")
    args = ap.parse_args()
    rows = []
    for code in args.codes.split(","):
        for m in args.models.split(","):
            for B in (1, 128 if code in LARGE else args.batch):
                r = subprocess.run([sys.executable, "-c", CHILD, m, code, str(B), args.runs_root], capture_output=True, text=True)
                line = [l for l in r.stdout.splitlines() if l.startswith("@@")]
                d = json.loads(line[-1][2:]) if line else dict(model=m, code=code, B=B, error=(r.stderr.strip().splitlines() or ["no output"])[-1][:200])
                rows.append(d)
                if "error" in d:
                    print(f"{code:10s} {m:11s} B={B:<4d} {d['error']}", flush=True)
                else:
                    print(f"{code:10s} {m:11s} B={B:<4d} weights {d['weights_mib']:7.1f}  inputs {d['inputs_mib']:6.2f}  workspace {d['workspace_mib']:7.1f}  "
                          f"activations {d['activation_mib']:8.1f}  peak alloc {d['peak_allocated_mib']:8.1f}  reserved {d['peak_reserved_mib']:8.1f} MiB", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out + ".json", "w"), indent=1)
    cols = ["code", "model", "B", "params", "weights_mib", "inputs_mib", "workspace_mib", "activation_mib", "peak_allocated_mib", "peak_reserved_mib", "gpu", "torch", "source", "error"]
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out}.json / .csv")


if __name__ == "__main__":
    main()
