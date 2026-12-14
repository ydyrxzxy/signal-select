"""通用工程工具：日志、随机种子、JSON 读写、计时、原子写。

所有脚本统一从这里取 logger / seed，避免各模块各自配置造成的不一致。
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_LOGGER_NAME = "newsig"


def get_logger(name: str | None = None) -> logging.Logger:
    """返回 newsig 命名空间下的 logger（不重复加 handler）。"""
    base = logging.getLogger(_LOGGER_NAME)
    if not base.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                                         datefmt="%H:%M:%S"))
        base.addHandler(h)
        base.setLevel(logging.INFO)
        base.propagate = False
    if name:
        lg = logging.getLogger(f"{_LOGGER_NAME}.{name}")
        lg.setLevel(base.level)
        return lg
    return base


def setup_logging(level: int | str = logging.INFO) -> logging.Logger:
    lg = get_logger()
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    lg.setLevel(level)
    for child in lg.manager.loggerDict.values():
        if isinstance(child, logging.Logger) and child.name.startswith(_LOGGER_NAME + "."):
            child.setLevel(level)
    return lg


def set_seed(seed: int) -> None:
    """固定 Python / NumPy / (可选) Torch 随机种子，保证可复现。"""
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    try:  # torch 是可选的
        import torch  # type: ignore

        torch.manual_seed(int(seed))
    except Exception:  # noqa: BLE001
        pass


def save_json(obj, path, *, indent: int = 1) -> str:
    """原子写 JSON（UTF-8，保留中文）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=indent)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return str(p)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return str(p)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    """计时上下文：yield 一个可写入结果 dict 的 holder。"""
    t0 = time.perf_counter()
    holder: dict = {}
    try:
        yield holder
    finally:
        holder["elapsed_s"] = round(time.perf_counter() - t0, 3)
        if logger is not None:
            logger.info("%s 完成，耗时 %.3f s", label, holder["elapsed_s"])
