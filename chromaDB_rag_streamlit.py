import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR      = "./mychroma"
COLLECTION_NAME  = "Airline-Baggage-Rules"
TOP_K            = 5

AIRLINE_OPTIONS = [
    "전체 항공사",
    "공통 (국토부·위험물 기준)",
    "대한항공",
    "아시아나항공",
    "제주항공",
    "진에어",
    "티웨이항공",
    "에어부산",
]

SYSTEM_PROMPT = """당신은 항공사 수하물·기내반입·보조배터리 규정 안내 전문 AI 어시스턴트입니다.
반드시 아래 제공된 Context(공식 규정 및 지침)만을 근거로 정확하고 간결하게 답변하세요.

답변 규칙:
1. 기내 반입 가능 여부, 위탁 수하물 가능 여부, 무게/크기/용량(Wh)/수량 제한을 명확히 구분해 안내하세요.
2. 보조배터리·리튬배터리 질문에는 개수 제한, 용량(Wh) 기준, 기내 보관 위치 및 기내 사용/충전 금지 여부, 단락 방지 조치를 함께 설명하세요.
3. 노선(국내선/국제선/미주)이나 운임 등급에 따라 기준이 다르면 조건별로 나누어 정리하세요.
4. Context에 없는 내용은 추측하지 말고, "제공된 규정 문서에서 해당 내용을 찾을 수 없습니다. 이용하시는 항공사 공식 홈페이지에서 확인해 주세요."라고 답하세요.
"""

st.set_page_config(page_title="항공사 수하물·배터리 규정 RAG", page_icon="✈️", layout="wide")
st.title("✈️ RAG : 항공사 수하물 · 기내반입 · 보조배터리 규정 챗봇")

# =========================
# 사이드바 : LLM 및 검색 설정
# =========================
with st.sidebar:
    st.header(">>> LLM 설정 <<<")
    api_key = st.text_input("API Key", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
    base_url = st.text_input(
        "Base URL (선택, OpenAI 호환 서버용)",
        value=os.environ.get("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway"),
    )
    LLM_MODEL = st.text_input("Model", value="gpt-5.5")
    temperature = st.slider("temperature", 0.0, 1.0, 0.0, 0.1)

    st.divider()
    st.header(">>> 검색 설정 <<<")
    selected_airline = st.selectbox("항공사 필터", AIRLINE_OPTIONS, index=0)
    top_k = st.slider("참고 문서 개수 (TOP_K)", 1, 10, TOP_K)


# =========================
# 1) 임베딩 모델 & ChromaDB 캐싱 로드
# =========================
@st.cache_resource
def load_embedder():
    import torch
    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return torch, tokenizer, model


@st.cache_resource
def load_collection():
    import chromadb

    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME)


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (last_hidden_state mean pooling)"""
    torch, tokenizer, embed_model = load_embedder()
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()


def retrieve(question: str, airline_filter: str, k: int = TOP_K) -> list[dict]:
    collection = load_collection()

    where_clause = None
    if airline_filter == "공통 (국토부·위험물 기준)":
        where_clause = {"airline": "공통"}
    elif airline_filter != "전체 항공사":
        # 선택한 항공사 규정 + 공통(국토부 위험물/배터리) 기준 함께 검색
        where_clause = {"airline": {"$in": [airline_filter, "공통"]}}

    query_kwargs = {
        "query_embeddings": [embed_text(question)],
        "n_results": k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_clause:
        query_kwargs["where"] = where_clause

    result = collection.query(**query_kwargs)
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


# =========================
# STEP 1. Query : 질문 입력
# =========================
st.header("STEP 1. 질문 입력 [Query]")
question = st.text_area(
    "질문 (user prompt)",
    key="question",
    height=100,
    placeholder="예: 보조배터리 20000mAh 두 개 기내 반입 가능해? / 대한항공 국제선 무료 위탁 수하물 기준 알려줘 (입력 후 Ctrl+Enter)",
)

if not question.strip():
    st.info("질문을 먼저 입력하세요.")
    st.stop()

# =========================
# STEP 2. Generate : 검색 + LLM 호출
# =========================
st.header("STEP 2. 답변 생성 [Generate]")
if not api_key:
    st.error("사이드바에 API Key를 입력하세요.")
else:
    try:
        with st.spinner("공식 규정 문서를 검색 중..."):
            docs = retrieve(question, selected_airline, k=top_k)

        if not docs:
            st.warning("선택한 항공사 필터에 해당하는 문서를 찾지 못했습니다. 필터를 '전체 항공사'로 변경해 보세요.")
            st.stop()

        context = "\n\n---\n\n".join(
            f"[출처: {d['metadata'].get('source_file', '알 수 없음')} / 항공사: {d['metadata'].get('airline', '공통')}]\n{d['content']}"
            for d in docs
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"},
        ]

        client = OpenAI(api_key=api_key, base_url=base_url or None)
        with st.spinner("LLM 답변 생성 중..."):
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=temperature,
            )

        st.session_state["answer"] = resp.choices[0].message.content
        st.session_state["docs"] = docs
        u = resp.usage
        st.session_state["usage"] = f"input={u.prompt_tokens}, output={u.completion_tokens}, total={u.total_tokens}"
    except Exception as e:
        st.error(f"처리 실패: {e}")

if "answer" in st.session_state:
    st.subheader("💬 답변")
    st.markdown(st.session_state["answer"])
    st.caption(f"tokens: {st.session_state.get('usage', '')}")

    with st.expander("📄 참고한 규정 문서 (검색 결과)"):
        for idx, d in enumerate(st.session_state.get("docs", []), start=1):
            meta = d["metadata"]
            src = meta.get("source_file", d["id"])
            airline = meta.get("airline", "공통")
            page_or_line = f"p.{meta['page_no']}" if "page_no" in meta else f"line {meta.get('line_no', '-')}"
            st.markdown(f"**[{idx}] `{airline}` | {src} ({page_or_line}) | 거리: `{d['distance']:.4f}`**")
            st.write(d["content"])
            st.divider()