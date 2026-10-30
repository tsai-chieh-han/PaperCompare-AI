import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PaperCompareRAG:

  def __init__(
      self,
      persist_directory: str = "./vector_db",
      api_key: str = None,
      account_id: str = None,
  ):
    """初始化 RAG 管道：LLM 透過 Cloudflare 代理，Embedding 使用本地輕量模型"""
    self.persist_directory = persist_directory

    # 1. 初始化本地 Embedding 模型（完全免費、本機執行）
    self.embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 2. 初始化 LLM (改用 Cloudflare 最新支援的 Llama 3.3 模型)
    if account_id and api_key:
      cloudflare_base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
      self.llm = ChatOpenAI(
          model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",  # 使用最新的現行模型
          temperature=0.2,
          base_url=cloudflare_base_url,
          api_key=api_key,
      )
    else:
      # 備用：若未填寫 Cloudflare 則預設走 OpenAI 官方
      if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
      self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    self.text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )

  def process_pdfs(self, pdf_paths: list[str]):
    """讀取多篇 PDF 論文，進行切塊並建立向量資料庫 (Chroma)"""
    all_docs = []
    for path in pdf_paths:
      print("正在讀取論文：", path)
      if os.path.exists(path):
        loader = PyPDFLoader(path)
        docs = loader.load()
        print("讀取到的頁面數量：", len(docs))
        for doc in docs:
          doc.metadata["source_file"] = os.path.basename(path)
        all_docs.extend(docs)

    split_docs = self.text_splitter.split_documents(all_docs)

    self.vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=self.embeddings,
        persist_directory=self.persist_directory,
    )
    return len(split_docs)

  def generate_comparison_matrix(self, query: str) -> tuple[str, list]:
    """根據使用者問題，結合多篇論文內容生成比對結果與摘要（使用 LCEL 新架構）"""
    if not hasattr(self, "vectorstore"):
      return (
          "尚未載入或處理任何 PDF 論文，請先上傳 PDF 並建立向量資料庫。",
          [],
      )

    retriever = self.vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 10}
    )

    source_documents = retriever.invoke(query)
    # 將檢索結果寫入文字檔
    with open("debug_retrieval.txt", "w", encoding="utf-8") as f:
        f.write("========== 檢索結果統計 ==========\n")
        f.write(f"總共檢索到 {len(source_documents)} 個片段\n")

        for i, doc in enumerate(source_documents, 1):
            f.write(f"\n第 {i} 個片段\n")
            f.write(f"論文：{doc.metadata.get('source_file')}\n")
            f.write(f"頁碼：{doc.metadata.get('page', 0) + 1}\n")
            f.write(f"內容：{doc.page_content[:300]}\n")
            f.write("-" * 50 + "\n")

        f.write("\n========== 統計結束 ==========\n")

    print("檢索統計已儲存至 debug_retrieval.txt")

    # 定義 System 1 的基礎 Prompt
    prompt_template = """
    你是一個學術文獻比較助手。請根據以下檢索到的論文內容片段，回答使用者的問題。
    如果資料不足無法回答，請誠實告知，不要憑空捏造數據。

    【檢索到的論文片段】
    {context}

    【使用者問題】
    {question}

    【輸出格式要求】
    請嘗試整理出清晰的重點，若適用，請用表格或條列式進行多維度比較。
    """
    prompt = PromptTemplate.from_template(prompt_template)

    def format_docs(docs):
      formatted_docs = []

      for doc in docs:
          source = doc.metadata.get("source_file", "未知論文")
          page = doc.metadata.get("page", 0) + 1

          formatted_docs.append(
              f"【論文來源：{source}｜第 {page} 頁】\n"
              f"{doc.page_content}"
          )

      return "\n\n".join(formatted_docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | self.llm
        | StrOutputParser()
    )

    response_result = rag_chain.invoke(query)
    return response_result, source_documents