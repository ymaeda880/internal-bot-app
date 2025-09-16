import os
from pathlib import Path
from typing import List, Tuple, Dict

import streamlit as st
from dotenv import load_dotenv
import pdfplumber

from rag_utils import split_text, EmbeddingStore, NumpyVectorDB, ProcessedFilesSimple

# ====== 初期化 ======
load_dotenv()
st.set_page_config(page_title="Build KB from PDF (Structured Meta)", page_icon="📄", layout="wide")
st.title("📄 Build Knowledge Base from PDF (Structured Meta)")

pdf_dir = Path("pdf")
pdf_dir.mkdir(exist_ok=True)

# ====== オプション UI ======
with st.expander("📥 オプション設定", expanded=True):
    backend = st.radio("埋め込みバックエンド", ["local", "openai"], index=1)
    chunk_size = st.slider("チャンクサイズ（文字数）", 300, 2000, 900, 50)
    overlap = st.slider("オーバーラップ（文字数）", 0, 400, 150, 10)
    batch_size = st.slider("埋め込みバッチサイズ", 8, 256, 64, 8)
    reset = st.checkbox("既存のベクトルストアを初期化（作り直す）", value=False)
    skip_done = st.checkbox("前回処理済みPDFをスキップ（ファイル名で判定）", value=True)

# ====== 保存先ディレクトリ ======
store_name = "openai" if backend == "openai" else "local"
vs_dir = Path("vectorstore") / store_name
vs_dir.mkdir(parents=True, exist_ok=True)

# ====== 処理済みファイル管理 ======
pstore = ProcessedFilesSimple(vs_dir / "processed_files.json")

# ====== PDF ローダ ======
def load_pdf_pages(data_dir: Path) -> List[Tuple[str, int, str]]:
    results = []
    for p in sorted(data_dir.glob("*.pdf")):
        with pdfplumber.open(p) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    results.append((p.name, i, text))
    return results

# ====== 実行ボタン ======
st.write("📂 `pdf/` に PDF を置いてから実行してください。")
if st.button("🔨 PDF をベクトル化して保存", type="primary"):
    pages = load_pdf_pages(pdf_dir)
    if not pages:
        st.warning("抽出できたテキストがありませんでした。")
        st.stop()

    if store_name == "openai" and not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY が .env に設定されていません。")
        st.stop()

    estore = EmbeddingStore(backend=store_name)
    vdb = NumpyVectorDB(vs_dir)

    if reset:
        vdb.reset()
        pstore.reset()
        st.info(f"初期化しました: {vs_dir}")

    # ====== 前処理 ======
    to_process: Dict[str, List[Tuple[int, List[Tuple[str, int, int]]]]] = {}
    for fname, page_no, text in pages:
        chs = split_text(text, chunk_size=chunk_size, overlap=overlap)
        if chs:
            to_process.setdefault(fname, []).append((page_no, chs))

    if not to_process:
        st.warning("処理対象がありません。")
        st.stop()

    total_chunks = sum(len(chs) for file_items in to_process.values() for _, chs in file_items)
    st.write(f"対象PDF: **{len(to_process)}** 件 / チャンク総数: **{total_chunks}**")

    prog = st.progress(0.0)
    done_chunks = 0

    # ====== ベクトル化 ======
    for fname, items in to_process.items():
        if skip_done and pstore.is_done(fname):
            continue

        texts = []
        meta_items = []
        for page_no, chs in items:
            for idx, (chunk, start, end) in enumerate(chs):
                chunk_id = f"{fname}#p{page_no}#{idx}"
                meta_items.append({
                    "file": fname,
                    "page": page_no,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "text": chunk,
                    "span_start": start,
                    "span_end": end,
                })
                texts.append(chunk)

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_meta = meta_items[i:i + batch_size]
            embs = estore.embed(batch_texts, batch_size=batch_size)
            vdb.add(embs, batch_meta)
            done_chunks += len(batch_texts)
            prog.progress(done_chunks / total_chunks)

        pstore.mark_done(fname)

    st.success(f"✅ ベクトル化完了: {total_chunks} チャンクを保存しました ({vs_dir})")
    st.caption("meta.jsonl には file/page/chunk_id/chunk_index/span_start/span_end を含みます。")
