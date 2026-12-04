import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image
from pptx import Presentation


# VISION_MODEL = "qwen3.5:9b"
VISION_MODEL = "qwen2.5vl:3b"
IMAGE_MIN_SIZE = 120
SUPPORTED_FILES = {".pdf", ".pptx", ".ppt"}
DATE_PATTERN = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)


def sha1_bytes(data):
    return hashlib.sha1(data).hexdigest()


def sha1_file(path):
    digest = hashlib.sha1()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_tokens(text):
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except ImportError:
        pass
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def find_date(text, file_name):
    match = DATE_PATTERN.search(text) or DATE_PATTERN.search(file_name)
    return match.group(0) if match else ""


def markdown_table(rows):
    cleaned = []
    for row in rows:
        cleaned.append([str(cell or "").replace("|", r"\|").replace("\n", " ") for cell in row])
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    lines = ["| " + " | ".join(cleaned[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in cleaned[1:])
    return "\n".join(lines)

def shrink_image(image_bytes, max_size=800):
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_size, max_size))
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

def ollama_image_prompt(image_bytes, prompt):
    request_data = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(shrink_image(image_bytes)).decode("ascii")],
            }
        ],
        "think": False,
        "stream": False,
    }
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(request_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["message"]["content"].strip()


def get_image_caption(image_bytes, image_hash, no_vision, caption_cache):
    if no_vision:
        return "[Image captioning disabled]"
    if image_hash not in caption_cache:
        try:
            caption_cache[image_hash] = ollama_image_prompt(
                image_bytes,
                "Describe this image for a search index. Include visible text when readable.",
            )
        except Exception as error:
            print(f"  Skipping image caption ({type(error).__name__}: {error})", flush=True)
            return ""
        return caption_cache[image_hash]
    return caption_cache[image_hash]


def make_element(doc_id, file_name, doc_type, page, modality, section, topic, content, sequence):
    identity = f"{doc_id}|{page}|{modality}|{sequence}|{content}"
    return {
        "element_id": hashlib.sha1(identity.encode("utf-8")).hexdigest(),
        "doc_id": doc_id,
        "file_name": file_name,
        "doc_type": doc_type,
        "page": page,
        "modality": modality,
        "section": section,
        "topic": topic,
        "date": find_date(content, file_name),
        "content": content,
        "chunk_tokens": count_tokens(content),
    }


def add_element(elements, counts, doc_id, file_name, doc_type, page, modality,
                section, topic, content):
    if not content or not content.strip():
        return
    element = make_element(
        doc_id, file_name, doc_type, page, modality, section, topic,
        content.strip(), len(elements),
    )
    elements.append(element)
    counts[modality] += 1


def boxes_overlap(box_a, box_b):
    x0 = max(box_a[0], box_b[0])
    y0 = max(box_a[1], box_b[1])
    x1 = min(box_a[2], box_b[2])
    y1 = min(box_a[3], box_b[3])
    return x1 > x0 and y1 > y0


def image_dimensions(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        return image.size


def add_image_element(image_bytes, page, section, topic, doc_info, elements,
                      counts, seen_images, no_vision, caption_cache):
    width, height = image_dimensions(image_bytes)
    if width < IMAGE_MIN_SIZE or height < IMAGE_MIN_SIZE:
        return
    image_hash = sha1_bytes(image_bytes)
    if image_hash in seen_images:
        return
    seen_images.add(image_hash)
    caption = get_image_caption(image_bytes, image_hash, no_vision, caption_cache)
    add_element(
        elements, counts, doc_info["doc_id"], doc_info["file_name"],
        doc_info["doc_type"], page, "image", section, topic, caption,
    )


def process_pdf(path, doc_info, max_pages, no_vision, caption_cache, seen_images):
    try:
        import pymupdf as fitz
    except ImportError as error:
        raise RuntimeError("PDF support requires PyMuPDF. Install it with: pip install pymupdf") from error

    document = fitz.open(path)
    elements = []
    counts = {"text": 0, "table": 0, "image": 0}
    page_limit = min(len(document), max_pages) if max_pages else len(document)

    for page_index in range(page_limit):
        page = document[page_index]
        page_number = page_index + 1
        tables = []
        table_boxes = []
        if hasattr(page, "find_tables"):
            for table in page.find_tables().tables:
                table_content = markdown_table(table.extract())
                if table_content:
                    tables.append(table_content)
                    table_boxes.append(tuple(table.bbox))

        page_dict = page.get_text("dict")
        text_found = False
        section = path.stem
        text_parts = []
        for block in page_dict["blocks"]:
            if block.get("type") != 0:
                continue
            bounds = block["bbox"]
            if any(boxes_overlap(bounds, table_box) for table_box in table_boxes):
                continue
            lines = []
            font_size = 0
            for line in block.get("lines", []):
                line_text = "".join(span["text"] for span in line.get("spans", []))
                if line_text.strip():
                    lines.append(line_text.strip())
                for span in line.get("spans", []):
                    font_size = max(font_size, span.get("size", 0))
            block_text = "\n".join(lines).strip()
            if not block_text:
                continue
            text_found = True
            if font_size >= 16 or (
                len(block_text) < 100 and block_text.isupper() and any(c.isalpha() for c in block_text)
            ):
                section = block_text.splitlines()[0][:160]
            text_parts.append((section, block_text))

        for text_section, text in text_parts:
            add_element(
                elements, counts, doc_info["doc_id"], doc_info["file_name"],
                doc_info["doc_type"], page_number, "text", text_section,
                path.stem, text,
            )
        for table_text in tables:
            add_element(
                elements, counts, doc_info["doc_id"], doc_info["file_name"],
                doc_info["doc_type"], page_number, "table", section,
                path.stem, table_text,
            )

        if not text_found and not tables and not no_vision:
            page_image = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).tobytes("png")
            try:
                ocr_text = ollama_image_prompt(
                    page_image,
                    "Transcribe all readable text on this document page. Preserve its reading order. "
                    "Return only the transcription.",
                )
            except Exception as error:
                print(f"  Skipping OCR for page {page_number} ({type(error).__name__}: {error})", flush=True)
                ocr_text = ""
            add_element(
                elements, counts, doc_info["doc_id"], doc_info["file_name"],
                doc_info["doc_type"], page_number, "text", section,
                path.stem, ocr_text,
            )

        for image in page.get_images(full=True):
            image_data = document.extract_image(image[0])
            add_image_element(
                image_data["image"], page_number, section, path.stem, doc_info,
                elements, counts, seen_images, no_vision, caption_cache,
            )

    document.close()
    return elements, counts, page_limit


def slide_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == 6:
            yield from slide_shapes(shape.shapes)
        else:
            yield shape


def notes_text(slide):
    if not slide.has_notes_slide:
        return ""
    notes = slide.notes_slide.notes_text_frame.text.strip()
    notes = re.sub(r"(?m)^\s*Slide\s+\d+\s*$", "", notes).strip()
    return notes


def process_pptx(path, doc_info, max_pages, no_vision, caption_cache, seen_images):
    presentation = Presentation(path)
    elements = []
    counts = {"text": 0, "table": 0, "image": 0}
    slide_limit = min(len(presentation.slides), max_pages) if max_pages else len(presentation.slides)

    for slide_index, slide in enumerate(presentation.slides):
        if slide_index >= slide_limit:
            break
        page_number = slide_index + 1
        title_shape = slide.shapes.title
        section = title_shape.text.strip() if title_shape and title_shape.text.strip() else f"Slide {page_number}"
        text_parts = []
        if title_shape and title_shape.text.strip():
            text_parts.append(title_shape.text.strip())

        for shape in slide_shapes(slide.shapes):
            if shape == title_shape:
                continue
            if getattr(shape, "has_table", False):
                table_rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in shape.table.rows
                ]
                add_element(
                    elements, counts, doc_info["doc_id"], doc_info["file_name"],
                    doc_info["doc_type"], page_number, "table", section,
                    path.stem, markdown_table(table_rows),
                )
            elif getattr(shape, "has_chart", False):
                chart_rows = []
                chart = shape.chart
                categories = [str(category.label) for category in chart.plots[0].categories]
                chart_rows.append(["Series"] + categories)
                for series in chart.series:
                    chart_rows.append([series.name] + [str(value) for value in series.values])
                add_element(
                    elements, counts, doc_info["doc_id"], doc_info["file_name"],
                    doc_info["doc_type"], page_number, "table", section,
                    path.stem, markdown_table(chart_rows),
                )
            elif getattr(shape, "shape_type", None) == 13:
                add_image_element(
                    shape.image.blob, page_number, section, path.stem, doc_info,
                    elements, counts, seen_images, no_vision, caption_cache,
                )
            elif getattr(shape, "has_text_frame", False):
                text = shape.text.strip()
                if text:
                    text_parts.append(text)

        speaker_notes = notes_text(slide)
        if speaker_notes:
            text_parts.append("Speaker notes:\n" + speaker_notes)
        add_element(
            elements, counts, doc_info["doc_id"], doc_info["file_name"],
            doc_info["doc_type"], page_number, "text", section, path.stem,
            "\n".join(text_parts),
        )

    return elements, counts, slide_limit


def convert_ppt(path, temp_dir):
    office = shutil.which("libreoffice") or shutil.which("soffice")
    if not office:
        raise RuntimeError(f"Cannot process {path.name}: LibreOffice is not installed to convert .ppt files")
    result = subprocess.run(
        [office, "--headless", "--convert-to", "pptx", "--outdir", str(temp_dir), str(path)],
        check=True, capture_output=True, text=True, timeout=120,
    )
    converted = Path(temp_dir) / (path.stem + ".pptx")
    if not converted.exists():
        raise RuntimeError(f"LibreOffice did not create {converted.name}: {result.stdout} {result.stderr}".strip())
    return converted


def load_caption_cache(cache_path):
    if not cache_path.exists():
        return {}
    with open(cache_path, "r", encoding="utf-8") as file:
        cache = json.load(file)
    if not isinstance(cache, dict):
        raise ValueError(f"Caption cache must contain a JSON object: {cache_path}")
    return cache


def load_records(record_path):
    if not record_path.exists():
        return []
    with open(record_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = data.get("documents", [])
    if not isinstance(documents, list):
        raise ValueError(f"Record must contain a documents list: {record_path}")
    return documents


def read_elements(elements_path):
    elements = []
    if not elements_path.exists():
        return elements
    with open(elements_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                elements.append(json.loads(line))
    return elements


def summarize(records, element_count):
    return {
        "documents": len(records),
        "processed": sum(record["status"] == "processed" for record in records),
        "duplicates": sum(record["status"] == "duplicate" for record in records),
        "failed": sum(record["status"] == "failed" for record in records),
        "elements": element_count,
        "counts": {
            modality: sum(record["counts"][modality] for record in records)
            for modality in ("text", "table", "image")
        },
    }


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main():
    project_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Extract text, tables, and images for multimodal RAG.")
    parser.add_argument("--corpus", default=str(project_dir / "corpus"), help="Folder containing PDF and PowerPoint files")
    parser.add_argument("--out", default=str(project_dir / "index"), help="Output folder for the index and preprocessing record")
    parser.add_argument("--no-vision", action="store_true", help="Do not call Ollama for image captions or OCR")
    parser.add_argument("--limit", type=int, help="Process at most this many files")
    parser.add_argument("--max-pages", type=int, help="Process at most this many pages or slides per file")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the existing record, skipping files already processed",
    )
    args = parser.parse_args()

    corpus = Path(args.corpus)
    output = Path(args.out)
    if not corpus.is_dir():
        parser.error(f"Corpus folder does not exist: {corpus}")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.max_pages is not None and args.max_pages < 0:
        parser.error("--max-pages cannot be negative")

    output.mkdir(parents=True, exist_ok=True)
    elements_path = output / "elements.jsonl"
    record_path = output / "preprocessing_record.json"
    cache_path = output / "caption_cache.json"
    caption_cache = load_caption_cache(cache_path)
    files = sorted(
        (path for path in corpus.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_FILES),
        key=lambda path: str(path).lower(),
    )
    if args.limit is not None:
        files = files[:args.limit]

    records = []
    all_elements = []
    seen_files = {}
    seen_images = set()
    done_names = set()
    if args.resume:
        records = load_records(record_path)
        all_elements = read_elements(elements_path)
        done_names = {record["file_name"] for record in records}
        for record in records:
            seen_files[record["doc_id"]] = record["file_name"]
        print(
            f"Resuming from {record_path}: {len(records)} documents and "
            f"{len(all_elements)} elements already done",
            flush=True,
        )

    with open(elements_path, "a" if args.resume else "w", encoding="utf-8") as elements_file:
        for path in files:
            if path.name in done_names:
                print(f"Skipping {path.name} (already processed)", flush=True)
                continue
            print(f"Processing {path.name}...", flush=True)
            file_hash = sha1_file(path)
            if file_hash in seen_files:
                records.append({
                    "file_name": path.name,
                    "doc_id": file_hash,
                    "status": "duplicate",
                    "duplicate_of": seen_files[file_hash],
                    "pages": 0,
                    "elements": 0,
                    "counts": {"text": 0, "table": 0, "image": 0},
                })
                print(f"  Skipped byte-identical duplicate of {seen_files[file_hash]}", flush=True)
                save_json(record_path, {
                    "documents": records,
                    "totals": summarize(records, len(all_elements)),
                })
                continue
            seen_files[file_hash] = path.name
            doc_info = {
                "doc_id": file_hash,
                "file_name": path.name,
                "doc_type": path.suffix.lower().lstrip("."),
            }

            try:
                if path.suffix.lower() == ".pdf":
                    elements, counts, pages = process_pdf(
                        path, doc_info, args.max_pages, args.no_vision, caption_cache, seen_images,
                    )
                else:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        pptx_path = convert_ppt(path, temp_dir) if path.suffix.lower() == ".ppt" else path
                        elements, counts, pages = process_pptx(
                            pptx_path, doc_info, args.max_pages, args.no_vision, caption_cache, seen_images,
                        )
            except Exception as error:
                records.append({
                    "file_name": path.name,
                    "doc_id": file_hash,
                    "status": "failed",
                    "pages": 0,
                    "elements": 0,
                    "counts": {"text": 0, "table": 0, "image": 0},
                    "error": f"{type(error).__name__}: {error}",
                })
                print(f"  Failed to process {path.name}: {type(error).__name__}: {error}", flush=True)
                save_json(record_path, {
                    "documents": records,
                    "totals": summarize(records, len(all_elements)),
                })
                continue

            for element in elements:
                elements_file.write(json.dumps(element, ensure_ascii=False) + "\n")
            elements_file.flush()
            all_elements.extend(elements)
            records.append({
                "file_name": path.name,
                "doc_id": file_hash,
                "status": "processed",
                "pages": pages,
                "elements": len(elements),
                "counts": counts,
            })
            if not args.no_vision:
                save_json(cache_path, caption_cache)
            save_json(record_path, {
                "documents": records,
                "totals": summarize(records, len(all_elements)),
            })
            print(f"  {pages} pages/slides, {len(elements)} elements", flush=True)

    totals = summarize(records, len(all_elements))
    save_json(record_path, {"documents": records, "totals": totals})
    print(
        f"Totals: {totals['processed']} documents, {totals['elements']} elements "
        f"(text={totals['counts']['text']}, table={totals['counts']['table']}, "
        f"image={totals['counts']['image']}); duplicates={totals['duplicates']}; "
        f"failed={totals['failed']}",
        flush=True,
    )
    print(f"Wrote {elements_path} and {record_path}")


if __name__ == "__main__":
    main()