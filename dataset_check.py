# -*- coding: utf-8 -*-
"""
抽检 —— 判断「这批新数据还能不能直接用现有的权重和标定值」。

不重训，只体检。规则写死在这里，不靠临时判断：

    每批抽 30 个阵（不足 30 则全检），量两件事
        IoU 中位数     每阵 IoU（thr 0.5，与折分同口径）的中位数
        虚警率中位数   每阵虚警率（多报像素 ÷ 真值像素，thr 0.8 工作点）的中位数

    判定（按顺序）
        连续 3 次 IoU 中位数 < 0.50        → 重训
        虚警率连续 2 次 > 基线 × 2         → 重训
        本次 IoU 中位数 > 0.74             → 查标签口径（不重训）
        其余                               → 通过，不重训

为什么是这两个数
    0.50 比单折折分 0.6557 低 0.15、比折间波动（±0.06）低两个标准差以上，
    到 0.50 已经不是运气。虚警翻倍说明背景变了，模型还在按旧背景判。
    上界 0.74 是防反方向出错：多半是标签口径放宽了，或这批阵参与过训练。

用法
    python dataset_check.py 训练数据目录 --ckpt models/best_unet.pt
    python dataset_check.py 训练数据目录 --ckpt models/best_unet.pt --save-baseline
    python dataset_check.py 训练数据目录 --ckpt models/best_unet.pt --dry-run   # 只看数，不写历史

退出码
    0 通过（不重训）   1 触发重训   2 用法/数据错误
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import train_unet as T  # noqa: E402
from sonar.config import Params  # noqa: E402

# ---- 两个口径：折分看 0.5（和训练日志同尺子），虚警看工作点（和出图同尺子）----
THR_LOG = T.THR_LOG          # 固定 0.5，别改
THR_WORK = Params().unet_thr  # 跟系统默认走

# ---- 规则常量（改这里等于改规则，改完记得同步文档）----
IOU_RETRAIN = 0.50      # IoU 中位数低于此值，连续 3 次 → 重训
FP_MULT = 2.0           # 虚警率超过基线这个倍数，连续 2 次 → 重训
IOU_SUSPECT = 0.74      # IoU 中位数高于此值 → 查标签口径（不重训）
MEDIAN_N = 3            # 连续几次算「连续」
MEDIAN_FP = 2
SAMPLE_N = 30           # 每批抽几个阵
SEED = 12345            # 固定种子，同样的数据抽到同样的阵


def _log(msg: str) -> None:
    print(msg, flush=True)


def load_model(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ch = ck.get("channels", "s")
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                     in_channels=len(ch.split(",")), classes=1, activation=None)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ch, ck


def sample(cases: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """按数据集轮流抽，别让少数几个组占满样本。"""
    by_ds: dict[str, list[dict]] = {}
    for c in cases:
        by_ds.setdefault(c["dataset"], []).append(c)
    if len(cases) <= n:
        return cases
    rng = np.random.default_rng(seed)
    for v in by_ds.values():
        rng.shuffle(v)
    out, queues = [], [list(v) for v in by_ds.values()]
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return out


@torch.no_grad()
def one_case(model, c: dict, ch: str):
    x = T.build_input(c, ch)
    xp, (t, a) = T.pad32(x)
    logit = model(torch.from_numpy(xp[None]))
    prob = torch.sigmoid(logit)[0, 0, :t, :a].cpu().numpy()
    gt = c["mask"] > 0

    def stats(thr: float) -> tuple[int, int, int]:
        pred = prob > thr
        return (int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum()))

    tp5, fp5, fn5 = stats(THR_LOG)
    tp8, fp8, fn8 = stats(THR_WORK)
    gt_px = int(gt.sum())
    return {
        "key": c["key"],
        "iou5": tp5 / max(tp5 + fp5 + fn5, 1),
        "p8": tp8 / max(tp8 + fp8, 1),
        "r8": tp8 / max(tp8 + fn8, 1),
        "fp_rate": fp8 / max(gt_px, 1),     # 多报像素 ÷ 真值像素
        "gt_px": gt_px,
    }


def read_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def decide(iou_med: float, fp_med: float, hist: list[dict], base: dict | None):
    """返回 (是否重训, 判定名, 说明)。hist 里是历史记录（不含本次）。"""
    ious = [float(r["IoU中位数"]) for r in hist] + [iou_med]
    fps = [float(r["虚警率中位数"]) for r in hist] + [fp_med]

    reasons = []
    retrain = False

    if len(ious) >= MEDIAN_N and all(v < IOU_RETRAIN for v in ious[-MEDIAN_N:]):
        retrain = True
        reasons.append(f"连续 {MEDIAN_N} 次 IoU 中位数 < {IOU_RETRAIN:.2f}"
                       f"（{'、'.join(f'{v:.3f}' for v in ious[-MEDIAN_N:])}）")

    if base and MEDIAN_FP <= len(fps):
        lim = float(base["虚警率中位数"]) * FP_MULT
        if all(v > lim for v in fps[-MEDIAN_FP:]):
            retrain = True
            reasons.append(f"虚警率连续 {MEDIAN_FP} 次 > 基线 × {FP_MULT:g}"
                           f"（基线 {base['虚警率中位数']:.2%}，本次 {fp_med:.2%}）")

    if retrain:
        return True, "重训", "；".join(reasons)

    if iou_med > IOU_SUSPECT:
        return False, "查标签", (f"IoU 中位数 {iou_med:.3f} 高于 {IOU_SUSPECT:.2f}，"
                                 "多半是这批阵参与过训练，或标签口径放宽了——先核标签，不要重训")

    return False, "通过", "两项指标都在带内，不重训"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="抽检：判断这批数据要不要重训（不重训，只体检）")
    ap.add_argument("data", help="训练数据目录（含 manifest.json）")
    ap.add_argument("--ckpt", default=None,
                    help="权重路径，默认 <data 的上一级>/models/best_unet.pt")
    ap.add_argument("--n", type=int, default=SAMPLE_N, help=f"抽几个阵，默认 {SAMPLE_N}")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--baseline", default=None, help="基线文件，默认 <ckpt 所在目录>/抽检基线.json")
    ap.add_argument("--log", default=None, help="历史记录，默认 <ckpt 所在目录>/抽检记录.csv")
    ap.add_argument("--save-baseline", action="store_true", help="把本次结果写成基线")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写历史也不写基线")
    args = ap.parse_args(argv)

    root = Path(args.data)
    if not (root / "manifest.json").exists():
        _log(f"{root} 里没有 manifest.json —— 这不是导出的训练数据包")
        return 2

    ckpt = Path(args.ckpt) if args.ckpt else root.parent / "models" / "best_unet.pt"
    if not ckpt.exists():
        _log(f"找不到权重 {ckpt}")
        return 2
    base_path = Path(args.baseline) if args.baseline else ckpt.parent / "抽检基线.json"
    log_path = Path(args.log) if args.log else ckpt.parent / "抽检记录.csv"

    cases = [T.load_case(root, it) for it in T.read_manifest(root)]
    cases = [c for c in cases if c["mask"].sum() > 0]
    if not cases:
        _log("没有带真值的阵，抽检无从谈起（抽检需要真值算 IoU）")
        return 2

    model, ch, ck = load_model(ckpt)
    picked = sample(cases, args.n, args.seed)

    _log(f"权重：{ckpt.name}（ckpt 记录的留出阵折分 IoU {ck.get('iou', float('nan')):.4f}）")
    _log(f"数据：{root}  共 {len(cases)} 阵，抽 {len(picked)} 阵（seed {args.seed}）")
    _log(f"口径：IoU@{THR_LOG:g}（折分同尺子）／虚警率@{THR_WORK:g}（出图同尺子）")
    _log("")
    _log(f"{'阵':<30}{'IoU@%g' % THR_LOG:>9}{'P@%g' % THR_WORK:>8}"
         f"{'R@%g' % THR_WORK:>8}{'虚警率@%g' % THR_WORK:>11}")
    _log("-" * 68)

    t0 = time.time()
    rows = []
    for c in picked:
        r = one_case(model, c, ch)
        rows.append(r)
        _log(f"{r['key']:<30}{r['iou5']:>9.3f}{r['p8']:>8.3f}{r['r8']:>8.3f}{r['fp_rate']:>10.2%}")

    el = time.time() - t0
    iou_med = statistics.median(r["iou5"] for r in rows)
    fp_med = statistics.median(r["fp_rate"] for r in rows)
    iou_min = min(r["iou5"] for r in rows)
    _log("-" * 68)
    _log(f"{'中位数':<30}{iou_med:>9.3f}{'':>8}{'':>8}{fp_med:>10.2%}")
    _log(f"最差阵 {iou_min:.3f}　耗时 {el:.1f}s（单阵 {el / len(rows):.2f}s）")

    hist = read_history(log_path)
    base = None
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
        _log(f"基线：IoU 中位 {base['IoU中位数']:.3f}、虚警率中位 {base['虚警率中位数']:.2%}"
             f"（{base.get('建立时间', '?')}，{base.get('阵数', '?')} 阵）")
    else:
        _log("基线：还没有（第一次抽检，建议加 --save-baseline 把这次记成基线）")

    need, verdict, why = decide(iou_med, fp_med, hist, base)
    _log("")
    _log(f"判定：{verdict}　{why}")
    _log("结论：" + ("需要重训（43 个阵 30 轮，约 1.6 小时）。" if need
                    else "不需要重训，标定值继续用。"))

    if args.dry_run:
        _log("（--dry-run：本次不写历史、不写基线）")
        return 1 if need else 0

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["时间", "阵数", "权重", "IoU中位数",
                                          "最差阵IoU", "虚警率中位数", "判定", "说明"])
        if new:
            w.writeheader()
        w.writerow({"时间": stamp, "阵数": len(rows), "权重": ckpt.name,
                    "IoU中位数": f"{iou_med:.4f}", "最差阵IoU": f"{iou_min:.4f}",
                    "虚警率中位数": f"{fp_med:.6f}", "判定": verdict, "说明": why})
    _log(f"已记入 {log_path}")

    if args.save_baseline:
        base_path.write_text(json.dumps({
            "IoU中位数": round(iou_med, 4),
            "虚警率中位数": round(fp_med, 6),
            "最差阵IoU": round(iou_min, 4),
            "阵数": len(rows), "权重": ckpt.name,
            "数据目录": str(root), "建立时间": stamp,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        _log(f"已写入基线 {base_path}")

    return 1 if need else 0


if __name__ == "__main__":
    raise SystemExit(main())
