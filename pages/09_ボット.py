# pages/04_ボット.py
# ------------------------------------------------------------
# 💬 Internal Bot (RAG, No-FAISS) — 構造化メタ対応版
# - vectorstore/(openai|local) の vectors.npy + meta.jsonl（構造化メタ）を検索
# - 検索ヒットの出典は meta の file/page/chunk_id から整形して表示
# - OpenAI 回答 or Retrieve-only を選択
# - 簡易コスト見積り付き
# ------------------------------------------------------------

import os
from pathlib import Path
from typing import List, Tuple, Dict, Any

import streamlit as st
from dotenv import load_dotenv
import numpy as np

from rag_utils import EmbeddingStore, NumpyVectorDB, build_prompt
from openai import OpenAI
import random

# ========= ユーティリティ =========

def _count_tokens(text: str, model_hint: str = "cl100k_base") -> int:
    """可能なら tiktoken で厳密計測。失敗時は概算。"""
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model_hint)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, int(len(text) / 4))

def _fmt_source(meta: Dict[str, Any]) -> str:
    """構造化メタから出典表示用の短いラベルを整形"""
    f = str(meta.get("file", "") or "")
    p = meta.get("page", None)
    cid = str(meta.get("chunk_id", "") or "")
    if p is not None and f:
        base = f"{f} p.{int(p)}"
    else:
        base = f or "(unknown)"
    # chunk_id があれば括弧で付与
    return f"{base} ({cid})" if cid else base

def _format_contexts_for_prompt(hits: List[Tuple[int, float, Dict[str, Any]]]) -> List[str]:
    """
    build_prompt に渡す labeled contexts を生成:
    [S1] <text>\n[meta: file p.X / chunk_id / span_start-end]
    """
    labeled = []
    for i, (idx, score, meta) in enumerate(hits, 1):
        txt = str(meta.get("text", "") or "")
        file_label = _fmt_source(meta)
        s0 = int(meta.get("span_start", -1)) if meta.get("span_start", None) is not None else -1
        s1 = int(meta.get("span_end", -1)) if meta.get("span_end", None) is not None else -1
        span = f"{s0}-{s1}" if (s0 >= 0 and s1 >= 0) else "n/a"
        labeled.append(f"[S{i}] {txt}\n[meta: {file_label} / span={span} / score={score:.3f}]")
    return labeled

# =========================
# サンプル質問
# =========================
SAMPLES = {
    "補助金": [
        "この資料の補助対象経費・対象外経費の要件を簡潔にまとめてください。[出典を明記]",
        "この資料の補助対象者を簡潔にまとめてください。[出典を明記]",
        "申請スケジュールと主要な締切日を一覧で教えてください。",
        "中小企業者・小規模事業者の定義を比較表で示してください。",
    ],
    "環境ガイドライン": [
        "ガイドライン改定の背景を整理してください。",
        "環境報告の記載事項について教えてください。",
    ],
    "令和７年度環境省行政事業レビュー": [
        "令和７年度環境省行政事業レビューの参加者は。",
        "令和７年度環境省行政事業レビューにおいて放射線の健康管理について出た意見は？。",
        "令和７年度環境省行政事業レビューにおいて潮流発電について出た意見は？"
    ],
}
ALL_SAMPLES = [q for qs in SAMPLES.values() for q in qs]

# =========================
# Streamlit 準備
# =========================
load_dotenv()
st.set_page_config(page_title="Chat Bot (No-FAISS)", page_icon="💬", layout="wide")
st.title("💬 Internal Bot (RAG, No-FAISS)")

# TextArea とサイドバーの連動用
if "q" not in st.session_state:
    st.session_state.q = ""

def _set_question(text: str):
    st.session_state.q = text

with st.sidebar:
    st.header("設定")
    # ▼ デフォルトを openai（index=1）
    embed_backend = st.radio(
        "埋め込みバックエンド（作成時と一致）",
        ["local (sentence-transformers)", "openai"],
        index=1
    )
    top_k = st.slider("検索件数（Top-K）", 1, 12, 6, 1)

    st.subheader("回答スタイル")
    label_to_value = {
        "簡潔": "concise",
        "標準": "standard",
        "詳細": "detailed",
        "超詳細": "very_detailed",
    }
    detail_label = st.selectbox("詳しさ", list(label_to_value.keys()), index=2)
    detail = label_to_value[detail_label]

    cite = st.checkbox("出典を角括弧で引用（[S1] 等）", value=True)
    max_tokens = st.slider("最大トークン数", 256, 4000, 1200, 64)
    temperature = st.slider("temperature", 0.0, 1.0, 0.2, 0.05)

    answer_backend = st.radio("回答モデル", ["OpenAI", "Retrieve-only"], index=0)
    sys_inst = st.text_area("System Instruction", "あなたは優秀な社内のアシスタントです.", height=80)
    if answer_backend == "OpenAI" and not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY が .env にありません。")

    st.divider()

    # =========================
    # サンプル選択 UI
    # =========================
    st.subheader("🧪 デモ用サンプル質問")
    cat = st.selectbox("カテゴリを選択", ["（未選択）"] + list(SAMPLES.keys()))
    sample = ""
    if cat != "（未選択）":
        sample = st.selectbox("サンプル質問を選択", ["（未選択）"] + SAMPLES[cat])
    else:
        st.caption("カテゴリを選ぶか、下のランダム挿入を使えます。")

    cols_demo = st.columns(2)
    with cols_demo[0]:
        st.button(
            "⬇️ この質問を入力欄へセット",
            use_container_width=True,
            disabled=(sample in ("", "（未選択）")),
            on_click=lambda: _set_question(sample),
        )
    with cols_demo[1]:
        st.button("🎲 ランダム挿入", use_container_width=True,
                  on_click=lambda: _set_question(random.choice(ALL_SAMPLES)))

    # “即送信”ボタン（押すと本文側の送信と同等の挙動）
    send_now = st.button("🚀 サンプルで即送信", use_container_width=True,
                         disabled=(st.session_state.q.strip() == ""))

    st.divider()
    st.subheader("💵 料金計算（編集可）")
    fx_rate = st.number_input("為替レート (JPY/USD)", min_value=50.0, max_value=500.0, value=150.0, step=0.5)
    chat_in_price = st.number_input("Chat 入力単価 (USD / 1K tok)", min_value=0.0, value=0.00015, step=0.00001, format="%.5f")
    chat_out_price = st.number_input("Chat 出力単価 (USD / 1K tok)", min_value=0.0, value=0.00060, step=0.00001, format="%.5f")
    emb_price = st.number_input("Embedding 単価 (USD / 1K tok)", min_value=0.0, value=0.00002, step=0.00001, format="%.5f")

# backend ごとに保存先フォルダを合わせる
store_name = "openai" if embed_backend.startswith("openai") else "local"
vs_dir = Path("vectorstore") / store_name
vdb = NumpyVectorDB(vs_dir)

if not (vs_dir / "vectors.npy").exists():
    st.warning(f"ベクトルが見つかりません（{vs_dir}）。先に **Build KB** を同じバックエンドで実行してください。")
    st.stop()

# =========================
# 入力
# =========================
q = st.text_area("質問を入力", value=st.session_state.q, placeholder="この社内ボットに質問してください…", height=100)
if q != st.session_state.q:
    st.session_state.q = q

go_click = st.button("送信", type="primary")
go = go_click or ("send_now" in locals() and send_now)

# =========================
# 実行
# =========================
if go and st.session_state.q.strip():
    question = st.session_state.q
    try:
        # --- 検索 ---
        with st.spinner("検索中…"):
            estore = EmbeddingStore(backend="openai" if store_name == "openai" else "local")

            emb_tokens = 0
            if store_name == "openai":
                emb_tokens = _count_tokens(question, model_hint="text-embedding-3-small")

            qv = estore.embed([question])  # shape (1, d)
            raw_hits = vdb.search(qv, top_k=top_k)  # [(row_idx, score, meta_dict)]

        if not raw_hits:
            st.warning("該当コンテキストが見つかりませんでした。チャンクサイズや Top-K を調整して再試行してください。")
            st.stop()

        # 整形：[(ラベル番号, text, formatted_source, score)]
        contexts_display = []
        for i, (row_idx, score, meta) in enumerate(raw_hits, 1):
            txt = str(meta.get("text", "") or "")
            src_label = _fmt_source(meta)
            contexts_display.append((i, txt, src_label, float(score)))

        # --- 回答 ---
        chat_prompt_tokens = 0
        chat_completion_tokens = 0
        answer = None

        if answer_backend == "OpenAI":
            with st.spinner("回答生成中…"):
                # build_prompt へ渡す contexts は [S1] 形式で
                labeled_contexts = _format_contexts_for_prompt(raw_hits)
                prompt = build_prompt(
                    question,
                    labeled_contexts,
                    sys_inst=sys_inst,
                    style_hint=detail,
                    cite=cite,
                    strict=True,
                )
                client = OpenAI()
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    messages=[
                        {"role": "system", "content": "Follow the user's instruction carefully and answer in Japanese when possible."},
                        {"role": "user", "content": prompt},
                    ],
                )
                answer = resp.choices[0].message.content
                try:
                    chat_prompt_tokens = int(resp.usage.prompt_tokens or 0)
                    chat_completion_tokens = int(resp.usage.completion_tokens or 0)
                except Exception:
                    chat_prompt_tokens = _count_tokens(prompt, model_hint="gpt-4o-mini")
                    chat_completion_tokens = _count_tokens(answer or "", model_hint="gpt-4o-mini")

            st.subheader("🧠 回答")
            st.write(answer)
        else:
            st.subheader("🧩 取得のみ（要約なし）")
            st.info("Retrieve-only モードです。下の参照コンテキストを参照してください。")

        # --- 料金計算（概算） ---
        emb_cost_usd = (emb_tokens / 1000.0) * float(emb_price) if store_name == "openai" else 0.0
        chat_cost_usd = 0.0
        if answer_backend == "OpenAI":
            chat_cost_usd = (chat_prompt_tokens / 1000.0) * float(chat_in_price) + \
                            (chat_completion_tokens / 1000.0) * float(chat_out_price)
        total_usd = emb_cost_usd + chat_cost_usd
        total_jpy = total_usd * float(fx_rate)

        with st.container():
            st.markdown("### 💴 使用料の概算")
            cols = st.columns(3)
            with cols[0]:
                st.metric("合計 (JPY)", f"{total_jpy:,.2f} 円")
                st.caption(f"為替 {float(fx_rate):.2f} JPY/USD")
            with cols[1]:
                st.write("**内訳 (USD)**")
                st.write(f"- Embedding: `${emb_cost_usd:.6f}` ({emb_tokens} tok)")
                if answer_backend == "OpenAI":
                    st.write(f"- Chat 入力: `${(chat_prompt_tokens/1000.0)*float(chat_in_price):.6f}` ({chat_prompt_tokens} tok)")
                    st.write(f"- Chat 出力: `${(chat_completion_tokens/1000.0)*float(chat_out_price):.6f}` ({chat_completion_tokens} tok)")
                st.write(f"- 合計: `${total_usd:.6f}`")
            with cols[2]:
                st.write("**単価 (USD / 1K tok)**")
                st.write(f"- Embedding: `${float(emb_price):.5f}`")
                st.write(f"- Chat 入力: `${float(chat_in_price):.5f}`")
                st.write(f"- Chat 出力: `${float(chat_out_price):.5f}`")

        # --- 参照コンテキスト（回答の後・折りたたみ） ---
        with st.expander("🔍 参照コンテキスト（上位ヒット）", expanded=False):
            for i, txt, src_label, score in contexts_display:
                snippet = (txt[:1200] + "…") if len(txt) > 1200 else txt
                st.markdown(f"**[S{i}] score={score:.3f}**  `{src_label}`\n\n{snippet}")

    except Exception as e:
        st.error(f"検索/生成中にエラー: {e}")



      
