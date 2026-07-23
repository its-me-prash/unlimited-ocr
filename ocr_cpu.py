"""
CPU-only OCR fallback: no GPU, no server, no network.

Rasterizes PDFs with PyMuPDF and recognizes text with Tesseract, producing
the same output layout as infer.py (per-page .md files plus a merged
document). Quality is below the Unlimited-OCR model — especially for
handwriting and complex tables — but it runs on any machine.
See LOKALER_BETRIEB.md for the trade-offs.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PDF_DPI = 300
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def check_deps(need_pdf: bool):
    missing = []
    if need_pdf:
        try:
            import fitz  # noqa: F401
        except ImportError:
            missing.append("pymupdf            -> uv pip install pymupdf")
    try:
        import pytesseract
        from PIL import Image  # noqa: F401
    except ImportError:
        missing.append("pytesseract/Pillow -> uv pip install pytesseract Pillow")
        pytesseract = None
    if pytesseract is not None:
        try:
            pytesseract.get_tesseract_version()
        except Exception:
            missing.append(
                "tesseract binary   -> apt install tesseract-ocr tesseract-ocr-deu"
            )
    if missing:
        raise SystemExit(
            "Missing dependencies for CPU OCR (all local, one-time install):\n  "
            + "\n  ".join(missing)
        )


def resolve_lang(requested: str) -> str:
    import pytesseract

    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception:
        return requested
    wanted = requested.split("+")
    langs = [lang for lang in wanted if lang in available]
    if not langs:
        raise SystemExit(
            f"None of the requested OCR languages ({requested}) are installed. "
            f"Available: {sorted(available)}. "
            "Install e.g.: apt install tesseract-ocr-deu"
        )
    if len(langs) < len(wanted):
        print(f"Warning: using languages {'+'.join(langs)} (requested: {requested})")
    return "+".join(langs)


def pdf_to_images(pdf_path: str, dpi: int = PDF_DPI) -> list[str]:
    import fitz

    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    image_paths = []
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    for i, page in enumerate(doc):
        out_path = os.path.join(tmp_dir, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out_path)
        image_paths.append(out_path)
    doc.close()
    return image_paths


def collect_dataset_images(image_dir: str) -> list[str]:
    image_files = []
    for root, _, files in os.walk(image_dir):
        for name in files:
            if name.lower().endswith(IMAGE_EXTS):
                image_files.append(os.path.join(root, name))
    return sorted(image_files)


def build_jobs(args) -> tuple[list[tuple[str, str | None]], str | None]:
    if args.pdf:
        image_files = pdf_to_images(args.pdf, dpi=args.dpi)
        tmp_dir = os.path.dirname(image_files[0]) if image_files else None
        prefix = os.path.splitext(os.path.basename(args.pdf))[0]
        jobs = []
        for i, image_path in enumerate(image_files):
            output_file = None
            if args.output_dir:
                output_file = os.path.join(args.output_dir, f"{prefix}_page_{i + 1:04d}.md")
            jobs.append((image_path, output_file))
        return jobs, tmp_dir

    if not args.image_dir:
        raise ValueError("Either --image_dir or --pdf is required")
    image_files = collect_dataset_images(args.image_dir)

    jobs = []
    for image_path in image_files:
        output_file = None
        if args.output_dir:
            rel = os.path.relpath(image_path, args.image_dir)
            stem = os.path.splitext(rel)[0].replace(os.sep, "__")
            output_file = os.path.join(args.output_dir, f"{stem}.md")
        jobs.append((image_path, output_file))
    return jobs, None


def ocr_one(image_path: str, output_file: str | None, lang: str, psm: int, idx: int) -> dict:
    import pytesseract
    from PIL import Image

    name = os.path.basename(image_path)
    start = time.time()
    try:
        with Image.open(image_path) as img:
            text = pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")
    except Exception as e:
        print(f"  [{idx}] {name}: FAILED ({e})")
        return {"chars": 0, "text": ""}

    text = text.strip()
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(f"  [{idx}] {name}: {len(text)} chars, {time.time() - start:.1f}s")
    return {"chars": len(text), "text": text}


def merge_pdf_pages(args, jobs) -> str:
    prefix = os.path.splitext(os.path.basename(args.pdf))[0]
    merged_path = os.path.join(args.output_dir, f"{prefix}.md")
    parts = []
    for i, (_, output_file) in enumerate(jobs):
        content = ""
        if output_file and os.path.exists(output_file):
            with open(output_file, encoding="utf-8") as f:
                content = f.read().strip()
        if content:
            parts.append(f"<!-- page {i + 1} -->\n\n{content}")
        else:
            parts.append(f"<!-- page {i + 1}: no output -->")
    with open(merged_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    return merged_path


def run(args):
    jobs, tmp_dir = build_jobs(args)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    mode = "pdf_pages" if args.pdf else "dataset_images"
    print(f"Mode: {mode}, pages={len(jobs)}, lang={args.lang}, workers={args.workers}")

    wall_start = time.time()
    results = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(ocr_one, image_path, output_file, args.lang, args.psm, i + 1): image_path
                for i, (image_path, output_file) in enumerate(jobs)
            }
            for future in as_completed(futures):
                results.append(future.result())
    finally:
        # Converted page images hold document content; never leave them in /tmp.
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if args.pdf and args.output_dir:
        merged_path = merge_pdf_pages(args, jobs)
        print(f"Merged document: {merged_path}")

    wall_time = time.time() - wall_start
    successful = sum(1 for r in results if r["chars"] > 0)
    print(f"\n{'=' * 60}")
    print("CPU OCR Results:")
    print(f"  Pages: {successful}/{len(jobs)}")
    print(f"  Wall time: {wall_time:.2f}s")
    print(f"{'=' * 60}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="CPU-only OCR fallback (Tesseract): PDF pages or image directories to Markdown, fully offline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image_dir", default="", help="Directory of images")
    parser.add_argument("--pdf", default="", help="PDF file; each page is converted and recognized")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--lang", default="deu+eng", help="Tesseract language(s), e.g. deu+eng")
    parser.add_argument("--psm", type=int, default=3, help="Tesseract page segmentation mode")
    parser.add_argument("--dpi", type=int, default=PDF_DPI, help="Rasterization DPI for PDF pages")
    parser.add_argument("--workers", type=int, default=2, help="Parallel pages; keep low on weak machines")
    return parser.parse_args()


def main():
    args = parse_args()
    check_deps(need_pdf=bool(args.pdf))
    args.lang = resolve_lang(args.lang)
    run(args)


if __name__ == "__main__":
    main()
