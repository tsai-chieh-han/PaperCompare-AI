import os
import tempfile
import streamlit as st
from rag_pipeline import PaperCompareRAG

# 頁面標題與配置
st.set_page_config(
    page_title="PaperCompare-AI (System 1 Prototype)", layout="wide"
)

st.title("📄 PaperCompare-AI: 多論文多維度比對助手")
st.markdown(
    "> **[System 1 快速原型]** 上傳多篇學術 PDF 論文，讓 AI 自動進行跨論文的內容摘要與多維度比較。"
)

# 側邊欄：Cloudflare 設定與檔案上傳
with st.sidebar:
  st.header("⚙️ 系統與雲端設定")
  use_cloudflare = st.checkbox("使用 Cloudflare 代理端點", value=True)

  if use_cloudflare:
    cf_account_id = st.text_input(
        "Cloudflare Account ID",
        type="default",
        help="輸入你的 Cloudflare 帳戶 ID",
    )
    cf_api_key = st.text_input(
        "Cloudflare API Token",
        type="password",
        help="輸入你的 Cloudflare API Key Token",
    )
  else:
    cf_account_id = None
    cf_api_key = st.text_input(
        "OpenAI API Key", type="password", help="直接使用 OpenAI API Key"
    )

  st.header("📁 上傳學術論文 (PDF)")
  uploaded_files = st.file_uploader(
      "請選擇要比較的 PDF 檔案（可多選）", type=["pdf"], accept_multiple_files=True
  )
  if uploaded_files:
    st.write("上傳檔案數量：", len(uploaded_files))
    st.write("上傳的檔案名稱：", [f.name for f in uploaded_files])

  initialize_btn = st.button("初始化向量資料庫 (Process PDFs)")

# 初始化狀態管理
if "rag_system" not in st.session_state:
  st.session_state.rag_system = None

if initialize_btn:
  if use_cloudflare and (not cf_account_id or not cf_api_key):
    st.error("請完整填寫 Cloudflare Account ID 與 API Token！")
  elif not use_cloudflare and not cf_api_key:
    st.error("請先輸入 OpenAI API Key！")
  elif not uploaded_files:
    st.error("請至少上傳一個 PDF 檔案！")
  else:
    with st.spinner("正在處理 PDF 並建立向量資料庫 (System 1)..."):
      pdf_paths = []
      os.makedirs("data", exist_ok=True)

      for idx, uploaded_file in enumerate(uploaded_files, start=1):
          # 為每篇論文建立獨立檔名，避免同名檔案互相覆蓋
          original_name = os.path.basename(uploaded_file.name)
          temp_name = f"paper_{idx}_{original_name}"
          temp_path = os.path.join("data", temp_name)

          with open(temp_path, "wb") as f:
              f.write(uploaded_file.getbuffer())

          pdf_paths.append(temp_path)

          print(f"第 {idx} 篇論文已儲存：{temp_path}")

      try:
        if use_cloudflare:
          rag = PaperCompareRAG(api_key=cf_api_key, account_id=cf_account_id)
        else:
          rag = PaperCompareRAG(api_key=cf_api_key)

        num_chunks = rag.process_pdfs(pdf_paths)
        st.session_state.rag_system = rag
        st.success(
            f"成功處理 {len(pdf_paths)} 篇論文，共切出 {num_chunks} 個文字片段！"
        )
      except Exception as e:
        st.error(f"初始化失敗: {str(e)}")

# 主介面：使用者提問與比對結果
st.header("🔍 跨論文查詢與維度比對")
user_query = st.text_area(
    "請輸入您的比對需求或問題",
    placeholder="例如：請比較這幾篇論文在核心方法、實驗數據與準確率上的差異，並整理成表格。",
)

if st.button("開始比對分析"):
  if st.session_state.rag_system is None:
    st.warning(
        "請先在左側上傳 PDF 並點擊「初始化向量資料庫」按鈕進行初始化。"
    )
  elif not user_query:
    st.warning("請輸入查詢問題！")
  else:
    with st.spinner("AI 正在跨論文檢索與生成比對矩陣..."):
      try:
        result, sources = (
            st.session_state.rag_system.generate_comparison_matrix(user_query)
        )

        st.subheader("📊 比對分析結果")
        st.markdown(result)

        with st.expander("查看引用的原始文件來源 (Source Chunks)"):
          for idx, doc in enumerate(sources):
            st.markdown(
                f"**來源 {idx+1}: {doc.metadata.get('source_file')} (第"
                f" {doc.metadata.get('page', 0) + 1} 頁)**"
            )
            st.text(doc.page_content[:300] + "...")
      except Exception as e:
        st.error(f"執行比對時發生錯誤: {str(e)}")