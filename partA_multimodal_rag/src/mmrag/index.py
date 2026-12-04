import argparse
import json
import pickle
import re
import urllib.request
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


EMBED_MODEL = "embeddinggemma-2"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 50
RRF_K = 60
EMBED_BATCH = 32
DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[2] / "index"

_CACHE = {}


def get_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        return None


ENCODER = get_encoder()


def encode_tokens(text):
    if ENCODER is not None:
        return ENCODER.encode(text)
    return text.split()


def decode_tokens(tokens):
    if ENCODER is not None:
        return ENCODER.decode(tokens)
    return " ".join(tokens)


def count_tokens(text):
    if ENCODER is not None:
        return len(ENCODER.encode(text))
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_long_text(text, chunk_tokens=CHUNK_TOKENS, overlap=CHUNK_OVERLAP):
    tokens = encode_tokens(text)
    if len(tokens) <= chunk_tokens:
        return [text]
    step = chunk_tokens - overlap
    parts = []
    start = 0
    while start < len(tokens):
        parts.append(decode_tokens(tokens[start:start + chunk_tokens]))
        if start + chunk_tokens >= len(tokens):
            break
        start += step
    return parts


def chunk_element(element):
    if element["modality"] == "text":
        parts = split_long_text(element["content"])
    else:
        parts = [element["content"]]
    chunks = []
    for index, part in enumerate(parts):
        chunk = dict(element)
        chunk["content"] = part
        chunk["chunk_id"] = f"{element['element_id']}_{index}"
        chunk["chunk_index"] = index
        chunk["chunk_count"] = len(parts)
        chunk["chunk_tokens"] = count_tokens(part)
        chunks.append(chunk)
    return chunks


def chunk_elements(elements):
    chunks = []
    for element in elements:
        chunks.extend(chunk_element(element))
    return chunks


def ollama_embed(texts):
    request_data = {"model": EMBED_MODEL, "input": texts}
    request = urllib.request.Request(
        OLLAMA_EMBED_URL,
        data=json.dumps(request_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["embeddings"]


def embed_texts(texts, batch_size=EMBED_BATCH):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        vectors.extend(ollama_embed(batch))
        print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)} chunks", flush=True)
    return vectors


def normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(index_dir):
    elements_path = index_dir / "elements.jsonl"
    if not elements_path.exists():
        raise FileNotFoundError(f"Missing {elements_path}. Run ingest.py first.")

    elements = read_jsonl(elements_path)
    chunks = chunk_elements(elements)
    print(f"Loaded {len(elements)} elements -> {len(chunks)} chunks", flush=True)

    texts = [chunk["content"] for chunk in chunks]
    print(f"Embedding {len(texts)} chunks with {EMBED_MODEL}...", flush=True)
    vectors = np.asarray(embed_texts(texts), dtype="float32")
    vectors = normalize_rows(vectors)

    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))

    bm25 = BM25Okapi([tokenize(text) for text in texts])
    with open(index_dir / "bm25.pkl", "wb") as file:
        pickle.dump(bm25, file)

    write_jsonl(index_dir / "chunks.jsonl", chunks)

    modality_counts = {}
    for chunk in chunks:
        modality_counts[chunk["modality"]] = modality_counts.get(chunk["modality"], 0) + 1
    print(f"Wrote faiss.index, bm25.pkl, chunks.jsonl to {index_dir}", flush=True)
    print(f"Chunks per modality: {modality_counts}", flush=True)
    return chunks


def load_index(index_dir):
    key = str(index_dir)
    if key not in _CACHE:
        faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        with open(index_dir / "bm25.pkl", "rb") as file:
            bm25 = pickle.load(file)
        chunks = read_jsonl(index_dir / "chunks.jsonl")
        _CACHE[key] = (faiss_index, bm25, chunks)
    return _CACHE[key]


def allowed_indices(chunks, topic, modality):
    allowed = []
    for index, chunk in enumerate(chunks):
        if topic is not None and chunk["topic"] != topic:
            continue
        if modality is not None and chunk["modality"] != modality:
            continue
        allowed.append(index)
    return allowed


def dense_ranking(query, faiss_index, allowed):
    vector = normalize_rows(np.asarray(ollama_embed([query]), dtype="float32"))
    scores, ids = faiss_index.search(vector, faiss_index.ntotal)
    scores, ids = scores[0], ids[0]
    allowed_set = set(allowed)
    return [(float(scores[i]), int(ids[i])) for i in range(len(ids)) if int(ids[i]) in allowed_set]


def bm25_ranking(query, bm25, allowed):
    scores = bm25.get_scores(tokenize(query))
    ranked = [(float(scores[i]), i) for i in allowed]
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked


def hybrid_ranking(query, faiss_index, bm25, allowed):
    scores = {}
    for rank, (_, index) in enumerate(dense_ranking(query, faiss_index, allowed)):
        scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (_, index) in enumerate(bm25_ranking(query, bm25, allowed)):
        scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = [(score, index) for index, score in scores.items()]
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked


def search(query, k=5, mode="hybrid", topic=None, modality=None, index_dir=None):
    index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
    faiss_index, bm25, chunks = load_index(index_dir)
    allowed = allowed_indices(chunks, topic, modality)
    if mode == "dense":
        ranked = dense_ranking(query, faiss_index, allowed)
    elif mode == "bm25":
        ranked = bm25_ranking(query, bm25, allowed)
    elif mode == "hybrid":
        ranked = hybrid_ranking(query, faiss_index, bm25, allowed)
    else:
        raise ValueError(f"Unknown mode: {mode} (use dense, bm25 or hybrid)")
    results = []
    for score, index in ranked[:k]:
        chunk = chunks[index]
        results.append({
            "score": round(score, 4),
            "chunk_id": chunk["chunk_id"],
            "file_name": chunk["file_name"],
            "page": chunk["page"],
            "modality": chunk["modality"],
            "topic": chunk["topic"],
            "section": chunk["section"],
            "content": chunk["content"],
        })
    return results


def main():
    project_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build dense (FAISS) and BM25 indexes for multimodal RAG.")
    parser.add_argument("--index", default=str(project_dir / "index"), help="Folder with elements.jsonl and output indexes")
    parser.add_argument("--query", default="credit card fraud detection methods", help="Sample query to run after building")
    parser.add_argument("--k", type=int, default=5, help="Number of results for the sample query")
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"], help="Retrieval mode for the sample query")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the index even if it already exists")
    args = parser.parse_args()

    index_dir = Path(args.index)
    index_dir.mkdir(parents=True, exist_ok=True)
    index_files = [index_dir / "faiss.index", index_dir / "bm25.pkl", index_dir / "chunks.jsonl"]

    if args.rebuild or not all(path.exists() for path in index_files):
        build_index(index_dir)
    else:
        print(f"Index already present in {index_dir} (use --rebuild to rebuild)", flush=True)

    print(f"Sample search [{args.mode}] for: {args.query}", flush=True)
    for rank, result in enumerate(search(args.query, args.k, args.mode, index_dir=index_dir), start=1):
        snippet = result["content"][:200].replace("\n", " ")
        print(
            f"  {rank}. score={result['score']} [{result['modality']}] "
            f"{result['file_name']} p.{result['page']}",
            flush=True,
        )
        print(f"     {snippet}", flush=True)


if __name__ == "__main__":
    main()
