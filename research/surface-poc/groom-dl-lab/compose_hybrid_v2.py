"""Compose 1280x960 side-by-side comparison panels for Hybrid A+C Clay V2."""
from __future__ import annotations

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REF_PHOTO = (
    "/Users/rodrigosouza/Library/Application Support/orca/agy-sessions/"
    "20be8cfed94881edf31f131a146600d1/brain/d76a5544-da4c-48a6-9868-aaa7c4d8e22f/"
    "heritage_rooster_ref_1798500475118.jpg"
)
DEFAULT_OUT_V2 = (
    "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/"
    "20be8cfed94881edf31f131a146600d1/showcase/dl-groom-lab-clay-v2"
)


def _load_font(size: int):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def fit_contain_or_cover(path: str, tw: int, th: int, mode: str = "cover") -> Image.Image:
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    if mode == "contain":
        scale = min(tw / iw, th / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        out = Image.new("RGB", (tw, th), (24, 26, 30))
        out.paste(im, ((tw - nw) // 2, (th - nh) // 2))
        return out
    scale = max(tw / iw, th / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def compose_side_by_side(
    left_path: str,
    right_path: str,
    left_label: str,
    right_label: str,
    title: str,
    out_path: str,
    left_mode: str = "cover",
    right_mode: str = "cover",
) -> None:
    W, H = 1280, 960
    header_h = 56
    panel_w = 639
    panel_h = H - header_h
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_label = _load_font(16)

    draw.text((20, 16), title, fill=(235, 238, 242), font=f_title)

    im_l = fit_contain_or_cover(left_path, panel_w, panel_h, mode=left_mode)
    im_r = fit_contain_or_cover(right_path, panel_w, panel_h, mode=right_mode)
    canvas.paste(im_l, (0, header_h))
    canvas.paste(im_r, (panel_w + 2, header_h))
    draw.line([(panel_w + 1, header_h), (panel_w + 1, H)], fill=(65, 70, 78), width=2)

    for x0, lbl in ((14, left_label), (panel_w + 16, right_label)):
        draw.rectangle([x0, H - 44, x0 + panel_w - 28, H - 10], fill=(16, 18, 22))
        draw.text((x0 + 12, H - 35), lbl, fill=(232, 236, 242), font=f_label)

    canvas.save(out_path)


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT_V2
    with open(os.path.join(out_dir, "hybrid_v2_metrics.json")) as f:
        m = json.load(f)
    tmp_dir = m["tmp_dir"]
    mb = m["hybrid_ac_body"]

    # 1. REAL PHOTO REF (left) vs HIBRIDO A+C CLAY V2 (right) — both square 1:1 scale!
    compose_side_by_side(
        REF_PHOTO,
        os.path.join(tmp_dir, "clay_v2_side_raw.png"),
        "REAL PHOTO REF (heritage_rooster_ref)",
        f"HIBRIDO A+C CLAY V2 ({mb['n_guides']}g + {mb['weight_size_kb']:.0f}KB SIREN MLP)",
        "Passo 1: Silhueta 1:1 — REAL PHOTO REF vs HIBRIDO A+C CLAY V2 (#b8b8b8, 0 Textura)",
        os.path.join(out_dir, "hybrid_v2_ref_vs_clay_side.png"),
        left_mode="contain",
        right_mode="contain",
    )

    # 2. Front + Rear 360
    compose_side_by_side(
        os.path.join(tmp_dir, "clay_v2_front.png"),
        os.path.join(tmp_dir, "clay_v2_rear.png"),
        "FRONT 360 (Broad Barrel Chest + Tucked Wings)",
        "REAR 360 (Dense Closed Tail + Saddle Cascade)",
        "Hibrido A+C Clay V2 — Front & Rear 360 Verification (#b8b8b8, 0 Textura)",
        os.path.join(out_dir, "hybrid_v2_clay_front_rear.png"),
        left_mode="cover",
        right_mode="cover",
    )
    print(f"[Hybrid-V2] Composed side-by-side panels in {out_dir}")


if __name__ == "__main__":
    main()
