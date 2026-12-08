"""Генерация синтетической галереи лиц: datasets/faces/SYNTH/<synth_NNN>/<synth_NNN_KK>.jpg.

Лица нарисованы программно (app/modules/face/synthetic.py), реальные люди и их фотографии не используются.
Запуск: python -m scripts.generate_faces [--persons 50] [--impressions 10]
Папка SYNTH перезаписывается целиком (другие источники галереи не трогаются)."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.modules.face import synthetic as sy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "datasets" / "faces" / "SYNTH"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--persons", type=int, default=sy.N_PERSONS, help="сколько людей (по умолчанию 50)")
    ap.add_argument("--impressions", type=int, default=sy.N_IMPRESSIONS, help="сколько снимков на человека (по умолчанию 10)")
    ap.add_argument("--quality", type=int, default=92, help="качество JPEG")
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    for pid in range(1, a.persons + 1):
        d = OUT / sy.person_name(pid)
        d.mkdir(parents=True, exist_ok=True)
        for imp in range(1, a.impressions + 1):
            cv2.imwrite(str(d / sy.image_name(pid, imp)), sy.render(pid, imp), [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        print(f"\r{pid}/{a.persons}", end="", flush=True)
    print(f"\nГотово: {a.persons} человек × {a.impressions} снимков в {OUT}")


if __name__ == "__main__":
    main()
