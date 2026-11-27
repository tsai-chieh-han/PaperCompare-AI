import asyncio
import json
import os
import sys
import traceback
from pathlib import Path

import streamlit as st
from mcp import Client, StdioServerParameters

# ==================================================
# MCP Client：負責啟動 MCP Server 並呼叫工具
# ==================================================


async def call_mcp_tool(tool_name, arguments, api_key, account_id=None):

  # 複製目前環境變數，保留 Python 執行環境所需設定
  env = os.environ.copy()

  # 避免使用到其他模式留下的 API Key
  env.pop("CLOUDFLARE_API_KEY", None)
  env.pop("CLOUDFLARE_ACCOUNT_ID", None)
  env.pop("OPENAI_API_KEY", None)

  # 根據使用者選擇設定 API Key
  if account_id:
    env["CLOUDFLARE_ACCOUNT_ID"] = account_id
    env["CLOUDFLARE_API_KEY"] = api_key
  else:
    env["OPENAI_API_KEY"] = api_key

# 強制子行程使用 UTF-8，避免 Windows cp950 造成 stdout 解碼失敗
  env["PYTHONUTF8"] = "1"
  env["PYTHONIOENCODING"] = "utf-8"

    # 設定 MCP Server 啟動參數
  server_params = StdioServerParameters(
    command=sys.executable,
    args=["-m", "mcp_servers.pdf_mcp_server"],
    env=env,
  ) 

  # 設定 MCP Server 啟動參數
  server_params = StdioServerParameters(
      command=sys.executable,
      args=["-m", "mcp_servers.pdf_mcp_server"],
      env=env,
  )

  # 啟動 MCP Client 並呼叫工具
  async with Client(server_params) as client:

    result = await client.call_tool(tool_name, arguments)

    # 檢查 MCP 工具是否執行失敗
    if result.is_error:
      error_message = "\n".join(
          item.text for item in result.content if hasattr(item, "text")
      )
      raise RuntimeError(error_message or "MCP 工具執行失敗")

    # 優先取得結構化資料
    if result.structured_content is not None:
      data = result.structured_content

      if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"{data['error']}\n\n{data.get('traceback', '')}")

      return data

    # 沒有結構化資料時，嘗試解析文字結果
    if result.content:
      text_result = result.content[0].text

      try:
        return json.loads(text_result)
      except (json.JSONDecodeError, TypeError):
        return text_result

    return {}


# ==================================================
# Streamlit 頁面設定
# ==================================================

st.set_page_config(page_title="PaperCompare-AI (System 2)", layout="wide")

st.title("📄 PaperCompare-AI: 多論文多維度比對助手")

st.markdown(
    "> **[System 2 MCP + Multi-Agent 整合版本]** 上傳多篇學術 PDF 論文，"
    "透過 MCP Server 執行論文索引、跨論文比較與 AuditAgent 事實查核。"
)


# ==================================================
# Session State：記錄系統狀態
# ==================================================

if "papers_indexed" not in st.session_state:
  st.session_state.papers_indexed = False

if "indexed_files" not in st.session_state:
  st.session_state.indexed_files = []


# ==================================================
# 側邊欄：API 設定與 PDF 上傳
# ==================================================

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
        help="輸入你的 Cloudflare API Token",
    )

  else:

    cf_account_id = None

    cf_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="直接使用 OpenAI API Key",
    )

  st.header("📁 上傳學術論文 (PDF)")

  uploaded_files = st.file_uploader(
      "請選擇要比較的 PDF 檔案（可多選）",
      type=["pdf"],
      accept_multiple_files=True,
  )

  if uploaded_files:
    st.write("上傳檔案數量：", len(uploaded_files))
    st.write("上傳的檔案名稱：", [f.name for f in uploaded_files])

  initialize_btn = st.button("初始化向量資料庫 (Process PDFs)")


# ==================================================
# 初始化向量資料庫
# ==================================================

if initialize_btn:

  # 檢查 API 設定
  if use_cloudflare and (not cf_account_id or not cf_api_key):

    st.error("請完整填寫 Cloudflare Account ID 與 API Token！")

  elif not use_cloudflare and not cf_api_key:

    st.error("請先輸入 OpenAI API Key！")

  elif not uploaded_files:

    st.error("請至少上傳一個 PDF 檔案！")

  else:

    try:

      with st.spinner("正在處理 PDF 並建立向量資料庫..."):

        # 建立 data 資料夾
        data_dir = Path(__file__).parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        pdf_filenames = []

        # 儲存使用者上傳的 PDF
        for idx, uploaded_file in enumerate(uploaded_files, start=1):

          original_name = Path(uploaded_file.name).name

          temp_name = f"paper_{idx}_{original_name}"

          temp_path = data_dir / temp_name

          with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

          pdf_filenames.append(temp_name)

          print(f"第 {idx} 篇論文已儲存：{temp_path}")

        # 透過 MCP Server 建立向量索引
        result = asyncio.run(
            call_mcp_tool(
                "index_papers",
                {"filenames": pdf_filenames},
                api_key=cf_api_key,
                account_id=cf_account_id if use_cloudflare else None,
            )
        )

        # 記錄初始化成功狀態
        st.session_state.papers_indexed = True
        st.session_state.indexed_files = pdf_filenames

        st.success(
            f"向量資料庫建立完成！共建立 {result['chunk_count']} 個文字片段。"
        )

        st.write("已建立索引的論文：")
        for filename in pdf_filenames:
          st.write(f"- {filename}")

    except Exception as e:

      st.session_state.papers_indexed = False

      st.error(f"建立向量資料庫時發生錯誤：{str(e)}")

      # 顯示完整錯誤追蹤，找出真正的原因
      st.subheader("詳細錯誤資訊")
      st.code(traceback.format_exc(), language="text")


# ==================================================
# 主介面：跨論文查詢與比較
# ==================================================

st.header("🔍 跨論文查詢與維度比對")

user_query = st.text_area(
    "請輸入您的比對需求或問題",
    placeholder=(
        "例如：請比較這幾篇論文在核心方法、"
        "實驗數據與準確率上的差異，並整理成表格。"
    ),
)

enable_audit = st.checkbox(
    "啟用 AuditAgent 事實查核與一致性審計（System 2）",
    value=True,
)

if st.button("開始比對分析"):

  if not st.session_state.papers_indexed:

    st.warning("請先在左側上傳 PDF 並點擊「初始化向量資料庫」按鈕。")

  elif not user_query.strip():

    st.warning("請輸入查詢問題！")

  elif not cf_api_key or (use_cloudflare and not cf_account_id):

    st.warning("請確認 API 設定是否完整！")

  else:

    try:

      with st.spinner(
          "AI 正在透過 MCP Server 進行跨論文檢索、比對與事實審計..."
      ):

        # 透過 MCP Server 呼叫比較工具
        result = asyncio.run(
            call_mcp_tool(
                "compare_papers",
                {
                    "query": user_query,
                    "use_audit": enable_audit,
                },
                api_key=cf_api_key,
                account_id=cf_account_id if use_cloudflare else None,
            )
        )

        # 取得回答、草稿、審計報告與引用來源
        answer = result.get("answer", "")
        draft_answer = result.get("draft_answer")
        audit_report = result.get("audit_report")
        citations = result.get("citations", [])

      st.subheader("📊 比對分析結果")
      st.markdown(answer)

      if audit_report:
        with st.expander("🛡️ AuditAgent 審計報告", expanded=True):
          col1, col2, col3 = st.columns(3)
          col1.metric(
              "審計狀態", "通過" if audit_report.get("passed") else "需留意風險"
          )
          col2.metric(
              "證據信心分數", f"{audit_report.get('confidence_score', 0):.2f}"
          )
          col3.metric("發現問題數", len(audit_report.get("findings", [])))

          if audit_report.get("summary"):
            st.info(f"**審計摘要：** {audit_report['summary']}")

          findings = audit_report.get("findings", [])
          if findings:
            for item in findings:
              loc = ""
              if item.get("source_file"):
                loc = f"（{item['source_file']}"
                if item.get("page"):
                  loc += f"，第 {item['page']} 頁"
                loc += "）"
              st.warning(
                  f"**[{item.get('severity', 'medium').upper()}]** "
                  f"`{item.get('category', 'general')}`{loc}：{item.get('message', '')}"
              )
          else:
            st.success("未發現明顯證據缺口或不一致問題。")

      if draft_answer and draft_answer != answer:
        with st.expander("📝 查看未經審計的初步草稿 (Draft Answer)"):
          st.markdown(draft_answer)

      with st.expander("查看引用的原始文件來源 (Source Chunks)"):

        for idx, citation in enumerate(citations, start=1):

          st.markdown(
              f"**來源 {idx}: {citation['filename']} "
              f"(第 {citation['page']} 頁)**"
          )

          st.text(citation["excerpt"] + "...")

    except Exception as e:

      st.error(f"執行比對時發生錯誤：{str(e)}")
      st.code(traceback.format_exc(), language="text")