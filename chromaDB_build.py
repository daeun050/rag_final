"""
JSONL / PDF 폴더 -> chunking -> ChromaDB 신규 생성 (항공사 수하물·배터리 규정용)

  - *.jsonl : 기존과 동일하게 '한 줄(line) = 한 chunk'로 저장
  - *.pdf   : 페이지 텍스트 추출 후 문자 단위 슬라이딩 윈도우로 청킹
  - 임베딩  : jhgan/ko-sroberta-multitask (max_length=512, attention_mask mean pooling)
  - 컬렉션  : Airline-Baggage-Rules

사용 예시:
  python chromaDB_build.py --folder "./data"
  python chromaDB_build.py --folder "./data" --append
"""
import argparse
import json
import sys
import time
from pathlib import Path

# =========================
# 설정
# =========================
DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "Airline-Baggage-Rules"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
PDF_CHUNK_SIZE = 500
PDF_CHUNK_OVERLAP = 100

TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "규정내용", "내용", "본문")

AIRLINE_KEYWORDS = {
    "대한항공": ("대한항공", "koreanair", "kal"),
    "아시아나항공": ("아시아나", "asiana", "oz"),
    "제주항공": ("제주항공", "jejuair", "7c"),
    "진에어": ("진에어", "jinair", "lj"),
    "티웨이항공": ("티웨이", "tway", "tw"),
    "에어부산": ("에어부산", "airbusan", "bx"),
    "공통": ("공통", "국토부", "국토교통부", "보조배터리", "위험물", "교통안전공단"),
}


def detect_airline(filename: str) -> str:
    lower = filename.lower()
    for airline, keywords in AIRLINE_KEYWORDS.items():
        if any(k in lower for k in keywords):
            return airline
    return "공통"


# =========================
# 1) 임베딩 (기존 방식 동일)
# =========================
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def count_truncated(self, texts: list[str]) -> int:
        ids = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        return sum(1 for x in ids if len(x) > self.max_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self.torch
        with torch.no_grad():
            tok = self.tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            )
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return vec.tolist()


# =========================
# 2) 파일 읽기 (JSONL & PDF)
# =========================
def read_lines(path: Path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def to_metadata(record: dict, skip_key: str | None) -> dict:
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:
            meta[k] = json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key: str | None) -> tuple[str, str | None]:
    if isinstance(record, dict):
        keys = (text_key,) if text_key else TEXT_KEYS
        for k in keys:
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def split_text(text: str, chunk_size: int = PDF_CHUNK_SIZE, overlap: int = PDF_CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def load_chunks(folder: Path, recursive: bool, text_key: str | None):
    jsonl_files = sorted(folder.glob("**/*.jsonl" if recursive else "*.jsonl"))
    pdf_files = sorted(folder.glob("**/*.pdf" if recursive else "*.pdf"))
    files = jsonl_files + pdf_files

    chunks, bad_lines, empty_lines = [], 0, 0
    used_keys = set()

    # 1) JSONL 처리
    for fp in jsonl_files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")
        default_airline = detect_airline(fp.name)
        n_before = len(chunks)

        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty_lines += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"  [경고] JSON 오류 건너뜀: {rel}:{lineno}")
                continue

            text, used = extract_text(record, text_key)
            if not text:
                empty_lines += 1
                continue
            used_keys.add(used)

            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta.setdefault("airline", default_airline)
            meta["source_file"] = rel
            meta["line_no"] = lineno

            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        print(f"  [JSONL] {rel} ({default_airline}): {len(chunks) - n_before:,} chunks")

    # 2) PDF 처리
    if pdf_files:
        from pypdf import PdfReader

        for fp in pdf_files:
            rel = str(fp.relative_to(folder)).replace("\\", "/")
            airline = detect_airline(fp.name)
            n_before = len(chunks)
            reader = PdfReader(str(fp))

            for page_idx, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                for sub_idx, piece in enumerate(split_text(page_text), start=1):
                    meta = {
                        "airline": airline,
                        "source_file": rel,
                        "page_no": page_idx,
                        "chunk_no": sub_idx,
                    }
                    chunks.append((f"{rel}:p{page_idx:04d}:c{sub_idx:03d}", piece, meta))
            print(f"  [PDF]   {rel} ({airline}): {len(chunks) - n_before:,} chunks")

    return files, chunks, bad_lines, empty_lines, used_keys


# =========================
# 3) ChromaDB 생성
# =========================
def build(folder: str, db_path: str, collection_name: str, text_key: str | None,
          recursive: bool, append: bool, embedder=None):
    import chromadb

    folder_p = Path(folder).expanduser()
    if not folder_p.is_dir():
        sys.exit(f"[오류] 폴더가 없습니다: {folder_p}")

    print(f"[1/3] 문서 읽는 중 (JSONL/PDF): {folder_p}")
    files, chunks, bad, empty, used_keys = load_chunks(folder_p, recursive, text_key)
    if not files:
        sys.exit("[오류] .jsonl 또는 .pdf 파일이 없습니다.")
    if not chunks:
        sys.exit("[오류] 읽은 chunk가 없습니다.")
    print(f"  -> 파일 {len(files)}개, chunk {len(chunks):,}개 (JSON 오류 {bad}줄, 빈 줄 {empty}줄)")

    print("[2/3] 임베딩 모델 로딩...")
    embedder = embedder or Embedder()
    n_trunc = embedder.count_truncated([c[1] for c in chunks])
    if n_trunc:
        print(f"  [주의] {n_trunc:,}개 chunk가 {MAX_LENGTH} 토큰을 초과해 뒤쪽이 잘려 임베딩됩니다.")

    print(f"[3/3] ChromaDB 저장: {db_path}")
    Path(db_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)

    if not append:
        try:
            client.delete_collection(collection_name)
            print(f"  기존 컬렉션 '{collection_name}' 삭제 후 새로 생성")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    t0 = time.time()
    total = len(chunks)
    for i in range(0, total, EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        ids = [b[0] for b in batch]
        docs = [b[1] for b in batch]
        metas = [b[2] for b in batch]
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embedder.embed(docs))
        done = min(i + EMBED_BATCH, total)
        if (done // EMBED_BATCH) % 10 == 0 or done == total:
            print(f"  {done:,}/{total:,} ({done / total:.0%})  경과 {time.time() - t0:.0f}s")

    print(f"\n완료: 컬렉션 '{collection_name}' = {collection.count():,}개 문서 -> {db_path}")
    return collection


def main():
    ap = argparse.ArgumentParser(description="항공사 규정 JSONL/PDF -> ChromaDB 생성")
    ap.add_argument("--folder", required=True, help="JSONL 또는 PDF 파일이 있는 폴더")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"ChromaDB 경로 (기본: {DEFAULT_DB})")
    ap.add_argument("--collection", default=COLLECTION_NAME, help=f"컬렉션 이름 (기본: {COLLECTION_NAME})")
    ap.add_argument("--text-key", default=None, help="JSONL 본문 키 (미지정 시 자동 탐색)")
    ap.add_argument("--no-recursive", action="store_true", help="하위 폴더 제외")
    ap.add_argument("--append", action="store_true", help="기존 컬렉션 유지 후 upsert")
    a = ap.parse_args()
    build(a.folder, a.db, a.collection, a.text_key, not a.no_recursive, a.append)


if __name__ == "__main__":
    main()