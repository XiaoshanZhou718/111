# -*- coding: utf-8 -*-
"""
检查导出的训练数据包能不能用 —— 给 bat 调用，只输出一行 ASCII：

    条目数|掩码来源|体积MB|失败数
    44|truth|46.2|0

为什么单独成文件：bat 里用 for /f 解析这行，让中文提示全由 bat 打
（GBK 控制台不会乱码），python 这边只吐数字和 truth/labels 这类英文。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("0|missing|0|0")
        return 2
    root = Path(sys.argv[1])
    man = root / "manifest.json"
    if not man.exists():
        print("0|missing|0|0")
        return 2
    try:
        m = json.loads(man.read_text(encoding="utf-8"))
    except Exception:
        print("0|broken|0|0")
        return 2

    items = m.get("items") or []
    srcs = sorted({str(i.get("mask_source") or "?") for i in items})
    mb = round((m.get("total_bytes") or 0) / 2 ** 20, 1)
    print(f"{len(items)}|{'/'.join(srcs)}|{mb}|{m.get('n_failed', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
