# pages/View_Meta_JSONL.py
# ------------------------------------------------------------
# 🗂️ vectorstore/(openai|local)/meta.jsonl ビューア（構造化メタ対応）
# - JSONL読み込み/可視化、CSV出力
# - vectors.npy 情報表示
# - 📦 バックアップ作成
# - 🧹 特定ファイルの削除（安全化）
# - 🧯 バックアップ一覧から選んで復元（NEW）
# ------------------------------------------------------------

from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple, Any
import json
import shutil
import re
import os

import numpy as np
import pandas as pd
import streamlit as st


# ---------- JSONL 読み込み ----------
def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception as e:
                st.warning(f"JSONL パース失敗: {path.name} の {i} 行目 / {e}")


# ---------- 安全ユーティリティ ----------
def ensure_backup_dir(base: Path) -> Path:
    bdir = base / "backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
    bdir.mkdir(parents=True, exist_ok=True)
    return bdir


def safe_copy(src: Path, dst_dir: Path) -> Optional[Path]:
    if src.exists():
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        return dst
    return None


def backup_all(base_dir: Path) -> Tuple[List[Path], Path]:
    """
    meta.jsonl / vectors.npy / processed_files.json を backup/<timestamp>/ にコピー
    """
    bdir = ensure_backup_dir(base_dir)
    copied: List[Path] = []
    for name in ["meta.jsonl", "vectors.npy", "processed_files.json"]:
        p = base_dir / name
        dst = safe_copy(p, bdir)
        if dst is not None:
            copied.append(dst)
    return copied, bdir


# ---------- processed_files.json の安全な読書き ----------
def load_processed_files(p: Path) -> Optional[List[Any]]:
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return [data]
    except Exception as e:
        st.warning(f"processed_files.json の読込に失敗: {e}")
        return None


def save_processed_files(p: Path, data: List[Any]) -> None:
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def extract_name(item: Any) -> Optional[str]:
    """
    processed_files.json の各要素から『ファイル名らしき文字列』を抽出。
    - dict の場合: file / filename / path / name を順に参照
    - 文字列の場合: そのまま採用
    """
    if isinstance(item, dict):
        for k in ("file", "filename", "path", "name"):
            v = item.get(k)
            if isinstance(v, str):
                return v
        return None
    if isinstance(item, str):
        return item
    return None


def filter_processed_list(items: List[Any], remove_files: List[str]) -> Tuple[List[Any], int]:
    rset = set(remove_files)
    kept, removed = [], 0
    for it in items:
        cand = extract_name(it)
        if isinstance(cand, str) and cand in rset:
            removed += 1
        else:
            kept.append(it)
    return kept, removed


# ---------- Backup の列挙/情報 ----------
def list_backup_dirs(base_dir: Path) -> List[Path]:
    """backup/<timestamp> ディレクトリを時系列降順で返す"""
    broot = base_dir / "backup"
    if not broot.exists():
        return []
    dirs = [p for p in broot.iterdir() if p.is_dir()]
    # タイムスタンプ名（YYYYmmdd-HHMMSS）優先で降順、だめなら mtime
    def sort_key(p: Path):
        try:
            return datetime.strptime(p.name, "%Y%m%d-%H%M%S")
        except Exception:
            return datetime.fromtimestamp(p.stat().st_mtime)
    return sorted(dirs, key=sort_key, reverse=True)


def file_size_readable(p: Path) -> str:
    try:
        n = p.stat().st_size
    except Exception:
        return "N/A"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.0f} PB"


def preview_backup(backup_dir: Path) -> pd.DataFrame:
    rows = []
    for name in ["meta.jsonl", "vectors.npy", "processed_files.json"]:
        p = backup_dir / name
        exists = p.exists()
        rows.append({
            "name": name,
            "exists": "✅" if exists else "❌",
            "size": file_size_readable(p) if exists else "N/A",
            "path": str(p)
        })
    return pd.DataFrame(rows)


def restore_from_backup(base_dir: Path, backup_dir: Path) -> Tuple[List[str], List[str]]:
    """
    backup_dir から base_dir に meta.jsonl / vectors.npy / processed_files.json を上書き復元
    戻り値: (restored, missing)
    """
    restored, missing = [], []
    for name in ["meta.jsonl", "vectors.npy", "processed_files.json"]:
        src = backup_dir / name
        dst = base_dir / name
        if src.exists():
            shutil.copy2(src, dst)
            restored.append(str(dst))
        else:
            missing.append(str(src))
    return restored, missing


# ---------- UI ----------
st.set_page_config(page_title="View meta.jsonl (Structured)", page_icon="🗂️", layout="wide")
st.title("🗂️ meta.jsonl ビューア（構造化メタ対応）")

with st.sidebar:
    st.header("読み込み設定")
    backend = st.radio("バックエンドを選択", ["openai", "local"], index=0)
    default_path = Path("vectorstore") / backend / "meta.jsonl"
    meta_path_str = st.text_input("meta.jsonl のパス", value=str(default_path))
    max_rows_read = st.number_input("読み込み最大行数（0=全件）", min_value=0, value=0, step=1000)

meta_path = Path(meta_path_str)
base_dir = meta_path.parent
vec_path = base_dir / "vectors.npy"
pf_path = base_dir / "processed_files.json"

if not meta_path.exists():
    st.error(f"meta.jsonl が見つかりません: {meta_path}")
    st.stop()

# ---------- 読み込み ----------
rows: List[Dict] = []
read_count = 0
for obj in iter_jsonl(meta_path):
    rows.append(obj)
    read_count += 1
    if max_rows_read and read_count >= max_rows_read:
        break

if not rows:
    st.warning("表示できるレコードがありませんでした。")
    st.stop()

df = pd.DataFrame(rows)

# 欠けているキーがあれば追加
for col in ["file", "page", "chunk_id", "chunk_index", "text", "span_start", "span_end"]:
    if col not in df.columns:
        df[col] = None

# 型の調整（表示・ソートの安定化）
df["page"] = pd.to_numeric(df["page"], errors="coerce")
df["chunk_index"] = pd.to_numeric(df["chunk_index"], errors="coerce")
df["span_start"] = pd.to_numeric(df["span_start"], errors="coerce")
df["span_end"] = pd.to_numeric(df["span_end"], errors="coerce")

# チャンク長
df["text"] = df["text"].astype(str)
df["chunk_len"] = df["text"].str.len()

# vectors.npy 情報
vec_dim: Optional[int] = None
n_vecs: Optional[int] = None
if vec_path.exists():
    try:
        arr = np.load(vec_path, mmap_mode="r")
        if arr.ndim == 2:
            n_vecs = int(arr.shape[0])
            vec_dim = int(arr.shape[1])
    except Exception as e:
        st.warning(f"vectors.npy の読み込みに失敗しました: {e}")

# 各行に vec_dim を追加（固定値）
df["vec_dim"] = vec_dim if vec_dim is not None else None

# ---------- サマリ ----------
left, right = st.columns([2, 1])
with left:
    st.subheader("概要")
    total = len(df)
    uniq_files = df["file"].dropna().nunique()
    avg_len = float(df["chunk_len"].mean()) if len(df) else 0.0
    st.markdown(f"- 読み込み件数: **{total:,}**")
    st.markdown(f"- ファイル数: **{uniq_files:,}**")
    st.markdown(f"- 平均チャンク長: **{avg_len:.1f} 文字**")
    if vec_dim is not None:
        st.markdown(f"- ベクトル次元数: **{vec_dim}**")
    if n_vecs is not None:
        st.markdown(f"- vectors.npy レコード数: **{n_vecs:,}**")
with right:
    st.subheader("ファイル別件数（上位）")
    topn = df.groupby("file", dropna=False).size().sort_values(ascending=False).head(10)
    st.dataframe(topn, use_container_width=True, height=320)

st.divider()

# ---------- 絞り込み ----------
st.subheader("絞り込み")
col1, col2, col3, col4 = st.columns([2, 1, 2, 1])

with col1:
    file_choices = sorted([f for f in df["file"].dropna().unique().tolist()])
    sel_files = st.multiselect("ファイルを選択（複数可）", file_choices, default=[])

with col2:
    # ページ範囲スライダー
    page_series = pd.to_numeric(df["page"], errors="coerce")
    if page_series.notna().any():
        min_page = int(page_series.min())
        max_page = int(page_series.max())
    else:
        min_page, max_page = None, None

    if min_page is None or max_page is None:
        st.caption("ページ情報がないため、ページ範囲の絞り込みは無効です。")
        page_range = None
    elif min_page == max_page:
        st.info(f"ページ範囲は **{min_page}** のみです。")
        page_range = (min_page, max_page)
    else:
        page_range = st.slider(
            "ページ範囲",
            min_value=int(min_page),
            max_value=int(max_page),
            value=(int(min_page), int(max_page)),
        )

with col3:
    q = st.text_input("本文キーワード（AND 検索）", value="", placeholder="空白区切りで AND 検索（例: 気候 2018 指針）")

with col4:
    limit = st.number_input("表示最大件数", min_value=10, max_value=200000, value=2000, step=1000)

# 実際の絞り込み
fdf = df.copy()

if sel_files:
    fdf = fdf[fdf["file"].isin(sel_files)]

if page_range is not None and min_page is not None:
    fdf = fdf[(fdf["page"] >= page_range[0]) & (fdf["page"] <= page_range[1])]

if q.strip():
    terms = [t for t in q.strip().split() if t]
    for t in terms:
        fdf = fdf[fdf["text"].str.contains(re.escape(t), case=False, na=False)]

with st.expander("並び替えオプション", expanded=False):
    sort_cols = st.multiselect("ソート列", ["file", "page", "chunk_index", "chunk_len"], default=["file", "page", "chunk_index"])
    ascending = st.checkbox("昇順で並べる", value=True)
if sort_cols:
    fdf = fdf.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")

st.caption(f"ヒット件数: {len(fdf):,} / 表示上限: {limit:,}")

show_cols = ["file", "page", "chunk_index", "chunk_id", "chunk_len", "vec_dim", "span_start", "span_end", "text"]
st.dataframe(fdf[show_cols].head(int(limit)), use_container_width=True, height=560)

# ---------- ダウンロード ----------
csv_bytes = fdf[show_cols].head(int(limit)).to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "CSV をダウンロード（表示中の絞り込み）",
    data=csv_bytes,
    file_name="meta_preview.csv",
    mime="text/csv",
)

st.info(f"読み込み元: {meta_path}\n対応するベクトル: {vec_path}")

st.divider()

# ============================================================
# 追加機能: バックアップ作成 / 特定ファイルの削除 / バックアップから復元
# ============================================================
st.subheader("🛠 メンテナンス")

mcol1, mcol2 = st.columns(2)

# --- 📦 バックアップ作成 ---
with mcol1:
    st.markdown("### 📦 バックアップを作成")
    st.caption("meta.jsonl / vectors.npy / processed_files.json を backup/<timestamp>/ にコピーします。")
    if st.button("📦 バックアップを作成", use_container_width=True):
        copied, bdir = backup_all(base_dir)
        if copied:
            paths = "\n".join(f"- {p}" for p in copied)
            st.success(f"バックアップ完了: {bdir}\n{paths}")
        else:
            st.warning("コピー対象ファイルが見つかりませんでした。")

# --- 🧹 選択ファイルを削除 ---
with mcol2:
    st.markdown("### 🧹 選択ファイルを削除")
    st.caption("上の『絞り込み』で選択したファイル（sel_files）を **完全に削除** します。実行前に必ずバックアップを。")

    del_preview = {}
    if sel_files:
        for f in sel_files:
            del_preview[f] = int((df["file"] == f).sum())
        st.write("削除プレビュー（meta.jsonl ヒット件数）:", del_preview)
    else:
        st.info("削除対象ファイルが選択されていません。")

    confirm_del = st.checkbox("バックアップ済みで、選択ファイルを削除することに同意します。")

    if st.button("🧹 選択ファイルを削除", type="primary", use_container_width=True, disabled=not (sel_files and confirm_del)):
        try:
            # 1) バックアップ
            copied, bdir = backup_all(base_dir)

            # 2) meta.jsonl の再構築と「有効エントリ」基準のインデックス作成
            keep_lines: List[str] = []
            keep_vec_indices: List[int] = []   # vectors.npy の残す行 index（0-based）
            removed_meta = 0

            valid_entry_idx = 0  # vectors.npy の行と対応する 0-based カウンタ

            with meta_path.open("r", encoding="utf-8") as f:
                for raw in f:
                    s = raw.strip()
                    if not s:
                        keep_lines.append(raw)  # 空行は保持（vectors 非対応）
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        keep_lines.append(raw)  # パース不可は保持（vectors 非対応）
                        continue

                    if isinstance(obj, dict):
                        fname = obj.get("file") or obj.get("filename") or obj.get("path") or obj.get("name")
                        if isinstance(fname, str) and fname in set(sel_files):
                            removed_meta += 1             # 削除
                            valid_entry_idx += 1          # vectors 対応 index を消費
                            continue
                        else:
                            keep_lines.append(json.dumps(obj, ensure_ascii=False) + "\n")
                            keep_vec_indices.append(valid_entry_idx)
                            valid_entry_idx += 1
                    else:
                        keep_lines.append(raw)  # dict 以外は meta に残す（vectors 非対応）

            # 書き戻し（meta.jsonl）
            with meta_path.open("w", encoding="utf-8") as f:
                f.writelines(keep_lines)

            # 3) vectors.npy の更新（有効エントリ数と一致する場合のみ）
            removed_vecs = 0
            if vec_path.exists():
                try:
                    vecs = np.load(vec_path)
                    if vecs.ndim == 2:
                        total_valid_entries = len(keep_vec_indices) + removed_meta
                        if vecs.shape[0] == total_valid_entries:
                            new_vecs = vecs[keep_vec_indices]
                            removed_vecs = vecs.shape[0] - new_vecs.shape[0]
                            np.save(vec_path, new_vecs)
                        else:
                            st.warning(
                                f"vectors.npy の行数 ({vecs.shape[0]}) が meta の有効エントリ数 ({total_valid_entries}) と一致しません。"
                                " ベクトルは変更せず meta.jsonl のみ更新しました（バックアップから復元可）。"
                            )
                    else:
                        st.warning("vectors.npy が2次元配列ではありません。更新をスキップしました。")
                except Exception as e:
                    st.warning(f"vectors.npy 更新時にエラーが発生: {e}")

            # 4) processed_files.json の更新（安全化）
            removed_pf = 0
            pf_list = load_processed_files(pf_path)
            if pf_list is not None:
                kept, removed_pf = filter_processed_list(pf_list, sel_files)
                try:
                    save_processed_files(pf_path, kept)
                except Exception as e:
                    st.warning(f"processed_files.json の保存に失敗: {e}")

            st.success(
                "削除完了 ✅\n"
                f"- meta.jsonl から削除: **{removed_meta:,} 行**\n"
                f"- vectors.npy から削除: **{removed_vecs:,} 行**（不一致時は 0）\n"
                f"- processed_files.json から削除: **{removed_pf:,} 件**\n"
                f"- バックアップ: {bdir}"
            )
            st.info("再読み込み（Rerun）すると反映後の内容が見られます。")

        except Exception as e:
            st.error(f"削除処理でエラーが発生しました: {e}")

st.divider()

# --- 🧯 バックアップから復元（NEW） ---
st.subheader("🧯 バックアップから復元")

bdirs = list_backup_dirs(base_dir)
if not bdirs:
    st.info("バックアップがまだありません。先に『📦 バックアップを作成』してください。")
else:
    # 時系列降順の一覧から選択
    labels = []
    for d in bdirs:
        # タイムスタンプと更新日時を併記
        ts = d.name
        try:
            mtime = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            mtime = "N/A"
        labels.append(f"{ts}  (updated: {mtime})")

    sel_idx = st.selectbox("復元するバックアップを選択", options=list(range(len(bdirs))), format_func=lambda i: labels[i], index=0)
    selected_dir = bdirs[sel_idx]

    st.caption(f"選択中のバックアップ: {selected_dir}")
    st.dataframe(preview_backup(selected_dir), use_container_width=True, height=180)

    # 復元前の安全情報
    st.warning(
        "復元は **上書き** です。現在の `meta.jsonl / vectors.npy / processed_files.json` は、必要なら手動でバックアップしてください。"
    )
    confirm_restore = st.checkbox("上書き復元に同意します（実行前にアプリを停止することを推奨）")

    # 復元ボタン
    if st.button("⏪ 選択したバックアップで復元", type="primary", use_container_width=True, disabled=not confirm_restore):
        try:
            restored, missing = restore_from_backup(base_dir, selected_dir)
            if restored:
                st.success("復元完了 ✅\n" + "\n".join(f"- {p}" for p in restored))
            if missing:
                st.warning("バックアップ内で見つからなかったファイル:\n" + "\n".join(f"- {p}" for p in missing))
            st.info("反映にはアプリの再読み込み（Rerun）が必要です。")
        except Exception as e:
            st.error(f"復元処理でエラーが発生しました: {e}")
