#!/usr/bin/env python3
"""Smoke test of the trainer (train/train.py) on the CPU: the path that makes the next network.

  python3 tests/train_smoke.py BUILD/maskfish [--jqnz BUILD/jqnz_tool] [--require]

1. The test network (tests/testnet.py) and the test network with threat features (--threats) are read as float
   weights (train.py --init NET) and exported again: each file must come back byte for byte, also from its
   compressed form (with --jqnz), so that training continues exactly from a published net.
2. The engine plays a few self-play games with each (selfplay, 112-byte TrainRecords), and the exact evaluation of
   train/hnn_ref.py (the trainer's teacher) equals the engine's on those positions, threat features included.
3. train.py trains one short epoch from each net on those records, on the CPU, and once from the plain net with
   --threats 64 (threat features added as zero rows: the net starts as it was).
4. The engine loads the trained nets and runs their bench.

Needs numpy, and PyTorch for steps 3 and 4 and for the trainer's side of step 1 (the CPU build is enough). Without
PyTorch it checks the net file reader (train/hnn_file.py) instead in step 1, says so and passes, unless --require.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"train_smoke: {' '.join(map(str, cmd))} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def engine(binary, *cmds):
    return run([binary], input="\n".join(cmds + ("quit",)) + "\n")


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        sys.exit(__doc__)
    binary = str(Path(args[0]).resolve())
    jqnz = str(Path(args[args.index("--jqnz") + 1]).resolve()) if "--jqnz" in args else ""
    torch = importlib.util.find_spec("torch") is not None
    if not torch and "--require" in args:
        sys.exit("train_smoke: PyTorch is not installed")
    if importlib.util.find_spec("numpy") is None:
        print("train_smoke: skipped (no numpy)")
        return
    sys.path.insert(0, str(ROOT / "train"))
    import hnn_file as HF  # noqa: E402  (train/hnn_file.py)
    TR = None
    if torch:
        import train as TR  # noqa: E402  (train/train.py)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        if jqnz:
            os.environ["HNN_JQNZ_TOOL"] = jqnz
        plain, thr = d / "net.hnn", d / "net-threats.hnn"
        run([sys.executable, str(ROOT / "tests" / "testnet.py"), str(plain)])
        run([sys.executable, str(ROOT / "tests" / "testnet.py"), str(thr), "--threats"])
        for net in (plain, thr):
            orig = net.read_bytes()
            nets = [net]
            if jqnz:
                run([jqnz, "z", str(net), str(net.with_suffix(".nnue"))])
                nets.append(net.with_suffix(".nnue"))
            for n in nets:
                if TR:
                    TR.HNN.from_net(str(n)).export(d / "back.hnn")
                else:
                    raw = n
                    if n.suffix == ".nnue":
                        run([jqnz, "d", str(n), str(d / "dec.hnn")])
                        raw = d / "dec.hnn"
                    HF.write(d / "back.hnn", HF.read(raw))
                if (d / "back.hnn").read_bytes() != orig:
                    sys.exit(f"train_smoke: FAIL, {n.name} read and exported again is not the same net")
            print(f"train_smoke: {', '.join(n.name for n in nets)} read and exported again "
                  f"({'train.py' if TR else 'hnn_file.py'}): the same bytes")

        for net in (plain, thr):
            for name, games, seed in (("data", 8, 1), ("val", 3, 2)):
                rec = d / f"{name}-{net.stem}.bin"
                out = engine(binary, f"selfplay evalfile {net} games {games} nodes 200 threads 2 seed {seed} out {rec}")
                if not rec.exists() or "selfplay done" not in out:
                    sys.exit(f"train_smoke: FAIL, no self-play records:\n{out}")
            print(f"train_smoke: {(d / f'data-{net.stem}.bin').stat().st_size // 112} training records ({net.name})")
        if not TR:
            print("train_smoke: pass without training (no PyTorch: train.py and hnn_ref.py not run)")
            return

        for net in (plain, thr):  # hnn_ref.py (the teacher) against the engine's evaluation, exactly
            check_reference(binary, net, d / f"data-{net.stem}.bin")

        runs = [("run", plain, []), ("run-threats", thr, []), ("run-add", plain, ["--threats", "64"])]
        for out_dir, net, extra in runs:
            data = d / f"data-{net.stem}.bin"
            log = run([sys.executable, str(ROOT / "train" / "train.py"), str(data), "--val-file",
                       str(d / f"val-{net.stem}.bin"), "--out", str(d / out_dir), "--init", str(net), "--device", "cpu",
                       "--threads", "2", "--epochs", "1", "--batch", "64", "--wt", "0", "--ws", "0.7", "--wr", "0.3",
                       *extra], cwd=str(d))
            best = d / out_dir / "best.hnn"
            if '{"epoch": 1' not in log or not best.exists():
                sys.exit(f"train_smoke: FAIL, the trainer wrote no epoch / best.hnn:\n{log[-2000:]}")
            want = 0 if net == plain and not extra else (int(extra[1]) if extra else 96)
            got = HF.read(best)["thr_w"]
            if (0 if got is None else got.shape[1]) != want:
                sys.exit(f"train_smoke: FAIL, {out_dir}/best.hnn has threat features of width "
                         f"{0 if got is None else got.shape[1]}, expected {want}")
            out = engine(binary, f"setoption name EvalFile value {best}", "bench")
            if "EvalFile loaded" not in out or "Nodes searched" not in out:
                sys.exit(f"train_smoke: FAIL, the engine cannot use the trained net {out_dir}:\n{out[-2000:]}")
            print(f"train_smoke: {out_dir}: trained {'with --threats 64 ' if extra else ''}from {net.name}, "
                  f"threat width {want}, the engine loads the result")
    print("train_smoke: pass (trained from the nets on the CPU, the engine loads the results)")


def check_reference(binary, net, records):
    """The engine's static evaluation ('eval') of the positions of the records equals hnn_ref.py's."""
    import numpy as np
    import hnn_ref as HR  # noqa: E402  (train/hnn_ref.py)
    sys.path.insert(0, str(ROOT / "tools"))
    from label import to_fen, REC  # noqa: E402  (tools/label.py: a record as a FEN)
    a = np.fromfile(records, dtype=np.uint8).reshape(-1, 112)[:600]
    cmds = [f"setoption name EvalFile value {net}"]
    for r in a.view(REC).reshape(-1):
        cmds += [f"position fen {to_fen(r)}", "eval"]
    out = engine(binary, *cmds)
    got = [int(line.split(" eval ")[1]) for line in out.splitlines() if line.startswith("classical ")]
    ref = HR.evaluate(HR.Net(str(net)), a)[2].tolist()
    bad = [i for i, (g, r) in enumerate(zip(got, ref)) if g != r]
    if len(got) != len(ref) or bad:
        sys.exit(f"train_smoke: FAIL, hnn_ref.py differs from the engine on {net.name}: {len(got)} / {len(ref)} values, "
                 f"{len(bad)} differ, first {bad[:3]}")
    print(f"train_smoke: hnn_ref.py equals the engine on {len(ref)} positions ({net.name})")


if __name__ == "__main__":
    main()
