"""OCR изображений счетов-фактур: Tesseract и/или PaddleOCR.

Результат: ocr_output/<engine>/<doc_id>.txt + ocr_output/<engine>/_timing.json
(время распознавания на документ — нужно для оценки общей скорости пайплайна).

Примеры:
  python src/ocr.py --engine paddle
  python src/ocr.py --engine tesseract --tesseract-cmd "C:/Program Files/Tesseract-OCR/tesseract.exe"
  python src/ocr.py --engine paddle --force          # перераспознать заново
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import IMAGES_DIR, OCR_DIR


# --------------------------------------------------------------------------- Tesseract
def find_tesseract(cmd: str | None) -> str | None:
    """Явный путь -> TESSERACT_CMD -> PATH -> стандартные папки установки."""
    import os
    import shutil

    candidates = [cmd, os.getenv("TESSERACT_CMD"), shutil.which("tesseract"),
                  r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
    return next((c for c in candidates if c and Path(c).exists()), None)


def make_tesseract(cmd: str | None):
    import cv2
    import pytesseract

    import os

    from config import ROOT
    local_tessdata = ROOT / "tools" / "tessdata"  # языковые данные без прав администратора
    if not os.getenv("TESSDATA_PREFIX") and local_tessdata.exists():
        os.environ["TESSDATA_PREFIX"] = str(local_tessdata)
    found = find_tesseract(cmd)
    if not found:
        raise SystemExit("Tesseract не найден: установите его (см. README) или укажите --tesseract-cmd")
    pytesseract.pytesseract.tesseract_cmd = found
    print(f"Tesseract: {found}, версия {pytesseract.get_tesseract_version()}")
    if "rus" not in pytesseract.get_languages(config=""):
        raise SystemExit("В Tesseract нет русского языка: положите rus.traineddata в папку tessdata")

    def run(img_path: Path) -> str:
        image = cv2.imread(str(img_path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return pytesseract.image_to_string(thresh, lang="rus+eng", config="--psm 4")

    return run


# --------------------------------------------------------------------------- PaddleOCR
def _boxes_to_lines(items: list[tuple[list[float], str]], y_tol: float = 0.6) -> str:
    """Собирает распознанные фрагменты в строки по вертикали (сохраняет табличную раскладку).

    items: [(x_min, y_min, x_max, y_max), text]
    """
    if not items:
        return ""
    items = sorted(items, key=lambda it: (it[0][1] + it[0][3]) / 2)
    lines: list[list] = []
    for box, text in items:
        yc, h = (box[1] + box[3]) / 2, box[3] - box[1]
        if lines:
            last = lines[-1]
            lyc = sum((b[1] + b[3]) / 2 for b, _ in last) / len(last)
            lh = sum(b[3] - b[1] for b, _ in last) / len(last)
            if abs(yc - lyc) < y_tol * max(h, lh):
                last.append((box, text))
                continue
        lines.append([(box, text)])
    return "\n".join(" ".join(t for _, t in sorted(line, key=lambda it: it[0][0])) for line in lines)


def make_paddle(lang: str):
    from paddleocr import PaddleOCR

    try:  # PaddleOCR 3.x
        ocr = PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False,
                        # oneDNN в paddle 3.x на Windows CPU падает (ConvertPirAttribute2RuntimeAttribute)
                        enable_mkldnn=False)
        v3 = True
    except TypeError:  # PaddleOCR 2.x
        ocr = PaddleOCR(lang=lang, use_angle_cls=False, show_log=False)
        v3 = False

    def run(img_path: Path) -> str:
        items = []
        if v3:
            for res in ocr.predict(str(img_path)):
                for box, text in zip(res["rec_boxes"], res["rec_texts"]):
                    items.append(([float(v) for v in box], text))
        else:
            for line in ocr.ocr(str(img_path), cls=False)[0] or []:
                pts, (text, _conf) = line
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                items.append(([min(xs), min(ys), max(xs), max(ys)], text))
        return _boxes_to_lines(items)

    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["tesseract", "paddle"], required=True)
    ap.add_argument("--tesseract-cmd", default=None, help="путь к tesseract.exe (если его нет в PATH)")
    ap.add_argument("--paddle-lang", default="ru")
    ap.add_argument("--force", action="store_true", help="перезаписать существующие .txt")
    args = ap.parse_args()

    out_dir = OCR_DIR / args.engine
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_path = out_dir / "_timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}

    run = make_tesseract(args.tesseract_cmd) if args.engine == "tesseract" else make_paddle(args.paddle_lang)
    images = sorted(IMAGES_DIR.glob("*.jpg")) + sorted(IMAGES_DIR.glob("*.png"))
    for i, img in enumerate(images, 1):
        txt = out_dir / f"{img.stem}.txt"
        if txt.exists() and not args.force:
            continue
        t0 = time.perf_counter()
        text = run(img)
        timing[img.stem] = round(time.perf_counter() - t0, 3)
        txt.write_text(text, encoding="utf-8")
        print(f"[{i}/{len(images)}] {img.stem}: {len(text)} симв., {timing[img.stem]} с")
        timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово: {out_dir}")


if __name__ == "__main__":
    main()
