"""生成桌面应用图标 ``packaging/icon.ico``（Pillow 绘制，可重复运行）。

图形语汇：深蓝圆角方块 + 青色/白色频谱波形柱（「新信号筛选」），256 px 起多尺寸打包。
运行：``python packaging/make_icon.py``（需要 Pillow；不参与运行时依赖）。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

SIZES = (16, 24, 32, 48, 64, 128, 256)
DEEP = (11, 31, 75)      # 深蓝
BRAND = (29, 78, 216)    # 品牌蓝
CYAN = (56, 189, 248)    # 青
WHITE = (255, 255, 255)
HEIGHTS = (0.30, 0.55, 0.92, 0.66, 0.38, 0.58, 0.32)


def render(size: int = 256, *, supersample: int = 4) -> Image.Image:
    """绘制单张图标（4× 超采样后缩回，边缘平滑）。"""
    s = size * supersample
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    grad = Image.new("RGBA", (s, s))
    gd = ImageDraw.Draw(grad)
    for y in range(s):
        t = y / (s - 1)
        col = tuple(int(DEEP[i] * (1 - t) + BRAND[i] * t) for i in range(3)) + (255,)
        gd.line([(0, y), (s, y)], fill=col)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.22), fill=255)
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    n = len(HEIGHTS)
    gap = s * 0.048
    bar_w = (s * 0.76 - gap * (n - 1)) / n
    x0 = (s - (bar_w * n + gap * (n - 1))) / 2
    cy = s * 0.5
    for i, h in enumerate(HEIGHTS):
        x = x0 + i * (bar_w + gap)
        hh = s * h * 0.42
        fill = WHITE + (255,) if i == 2 else CYAN + (255,)
        d.rounded_rectangle([x, cy - hh, x + bar_w, cy + hh], radius=bar_w / 2, fill=fill)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    out = Path(__file__).resolve().parent / "icon.ico"
    render(256).save(out, format="ICO", sizes=[(s, s) for s in SIZES])
    print(f"written: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
