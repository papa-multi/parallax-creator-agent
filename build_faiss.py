import json
import sys
from pathlib import Path

# Try local venv, then fall back to system site-packages
try:
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
except Exception:
    # best-effort: include global site-packages
    sys.path.append("/usr/local/lib/python3.10/dist-packages")
    import numpy as np  # type: ignore
    import faiss  # type: ignore
    from sentence_transformers import SentenceTransformer  # type: ignore

CORPUS_PATH = Path("data/corpus.jsonl")
INDEX_PATH = Path("data/faiss.index")
META_PATH = Path("data/faiss_meta.json")
MODEL_NAME = "all-MiniLM-L6-v2"


def load_corpus(limit: int = None):
    entries = []
    if not CORPUS_PATH.exists():
        print(f"Corpus not found at {CORPUS_PATH}", file=sys.stderr)
        return entries
    with CORPUS_PATH.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            try:
                obj = json.loads(line)
                entries.append(obj)
            except Exception:
                continue
    return entries


def main():
    entries = load_corpus()
    print(f"Loaded {len(entries)} corpus entries")
    if not entries:
        return

    model = SentenceTransformer(MODEL_NAME)
    vectors = []
    ids = []
    for idx, e in enumerate(entries):
        text = e.get("content") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        text = text[:1000]
        vec = model.encode(text)
        vectors.append(vec)
        ids.append(idx)

    if not vectors:
        print("No text to index.", file=sys.stderr)
        return

    arr = np.vstack(vectors).astype("float32")
    faiss.normalize_L2(arr)
    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps({"ids": ids}), encoding="utf-8")
    print(f"Wrote index to {INDEX_PATH} with {len(ids)} vectors")


if __name__ == "__main__":
    main()
