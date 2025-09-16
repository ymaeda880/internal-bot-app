import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="社内ボット (No-FAISS版)", page_icon="🤖", layout="wide")

st.title("🤖 社内ボット (no-FAISS版)")
st.markdown("""
左の **Pages** から  
- **Build KB**：`text/` にある .txt を分割→埋め込み→保存  
- **Chat Bot**：保存した知識ベースに対して質問  
を実行します。
""")

st.info("最初に **Build KB** を実行して知識ベースを作ってから、**Chat Bot** を使ってください。")
