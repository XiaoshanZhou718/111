# -*- coding: utf-8 -*-
"""
U-Net 判据效果对比 —— 同一份数据，跑「纯规则」和几种「规则+模型」，并排看指标。

用法：
    python bench_unet.py 数据目录 权重路径
    python bench_unet.py D:\\批次A D:\\结果\\models\\best_unet.pt

输出一张表：数量判对 / 像素 acc / 虚警 / 漏检 / 耗时。
换了新数据、或重训了模型之后，先跑这个再决定要不要在界面里勾「U-Net 判据」。

注意：这里为了公平，所有配置都关缓存、不渲染图（只算轨迹和核对），
所以耗时数字比界面里的"开始处理"小 —— 界面还要画 44 张三栏图。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sonar.batch import Batch            # noqa: E402
from sonar.config import Params          # noqa: E402


def run(tag: str, data: str, workers: int = 4, **kw):
    """跑一遍，返回 (逐阵检出数, 汇总行)。"""
    p = Params(**kw)
    out = Path(tempfile.mkdtemp()) / "out"
    b = Batch(p, out, use_cache=False, do_render=False, workers=workers)
    b.prepare([data])
    t0 = time.time()
    b.run(None)
    el = time.time() - t0

    det, n = {}, 0
    n_ok = n_fp = n_miss = 0
    accs = []
    for i, r in enumerate(b.results):
        for c in r.cases:
            v = c.verify or {}
            if "count_ok" not in v:
                continue
            n += 1
            det[(i, c.name)] = v["det_total"]
            n_ok += 1 if v["count_ok"] else 0
            n_fp += v.get("n_fp", 0)
            n_miss += v.get("miss_total", 0)
            accs.append(v.get("acc", 0.0))

    if not n:
        print(f"{tag:<22} 没有可核对的阵（数据里缺真值标签？）")
        return {}, None
    row = dict(tag=tag, n=n, ok=n_ok, acc=sum(accs) / n,
               fp=n_fp, miss=n_miss, sec=el, det=det)
    print(f"{tag:<22} {n_ok:>2}/{n} = {n_ok / n:6.1%}   acc {row['acc']:.3f}   "
          f"虚警 {n_fp:>3}   漏检 {n_miss:>3}   {el:5.1f}s", flush=True)
    return det, row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="对比纯规则与 U-Net 判据的效果")
    ap.add_argument("data", help="数据目录（含 npz 与真值的那一层）")
    ap.add_argument("ckpt", help="U-Net 权重 best_unet.pt")
    ap.add_argument("--workers", type=int, default=4, help="并行进程数，默认 4")
    args = ap.parse_args(argv)

    if not Path(args.data).exists():
        print(f"数据目录不存在：{args.data}")
        return 2
    if not Path(args.ckpt).exists():
        print(f"权重不存在：{args.ckpt}")
        return 2

    print(f"数据：{args.data}")
    print(f"权重：{args.ckpt}\n")
    print(f"{'配置':<22} {'数量判对':<12} {'像素acc':<10} {'虚警':<6} {'漏检':<6} 耗时")
    print("-" * 78)

    ref, base = run("① 纯规则（基线）", args.data, workers=args.workers)
    rows = [base]
    for tag, kw in (
        ("② 只 post（压虚警）", dict(unet_mode="post")),
        ("③ 只 pre（补漏检）", dict(unet_mode="pre")),
        ("④ both（默认）", dict(unet_mode="both")),
    ):
        _, row = run(tag, args.data, workers=args.workers,
                     unet_ckpt=args.ckpt, **kw)
        rows.append(row)

    good = [r for r in rows if r]
    if len(good) >= 2 and base:
        best = max(good[1:], key=lambda r: (r["ok"], r["acc"]))
        print("\n" + "=" * 78)
        print(f"基线 {base['ok']}/{base['n']}（{base['ok'] / base['n']:.1%}，acc {base['acc']:.3f}）"
              f"  →  最好 {best['tag']} {best['ok']}/{best['n']}"
              f"（{best['ok'] / best['n']:.1%}，acc {best['acc']:.3f}）")
        print(f"净增 {best['ok'] - base['ok']} 阵，"
              f"虚警 {base['fp']} → {best['fp']}，漏检 {base['miss']} → {best['miss']}")

        # 逐阵变化：改对了几个、改坏了几个
        fixed = [k for k in ref if best["det"].get(k) != ref[k]]
        print(f"\n检出数发生变化的阵：{len(fixed)} 个")
        for k in sorted(fixed):
            print(f"  {k[1]:<5} {ref[k]} → {best['det'][k]}")
        print("\n注意：检出数变化不等于变好/变差，"
              "要看是补回了真目标还是多报了假轨迹（对照三栏图确认）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
