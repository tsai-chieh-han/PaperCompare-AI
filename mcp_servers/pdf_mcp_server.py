"""MCP server for PaperCompare-AI's PDF comparison workflow.

Run from the repository root with:

    python -m mcp_servers.pdf_mcp_server

The server uses stdio transport so it can be registered in an MCP client
without exposing an HTTP port.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Annotated

from langchain_community.vectorstores import Chroma
from mcp.server.mcpserver import MCPServer
from pypdf import PdfReader

# 確保子行程 stdout/stderr 為 UTF-8，並將一般 print 導向 stderr 以免干擾 stdio MCP 協定
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
except ImportError:
    pass

from rag_pipeline import PaperCompareRAG

DATA_DIR = Path(os.getenv("PAPERCOMPARE_DATA_DIR", ROOT_DIR / "data")).resolve()
VECTOR_DB_DIR = Path(
    os.getenv("PAPERCOMPARE_VECTOR_DB_DIR", ROOT_DIR / "vector_db")
).resolve()

mcp = MCPServer("papercompare-ai")


def _pdf_path(filename: str) -> Path:
    """Resolve a data-directory PDF and reject path traversal."""
    candidate = (DATA_DIR / filename).resolve()
    if candidate.parent != DATA_DIR:
        raise ValueError("filename must refer to a PDF directly inside the data directory")
    if candidate.suffix.lower() != ".pdf":
        raise ValueError("filename must have a .pdf extension")
    if not candidate.is_file():
        raise FileNotFoundError(f"PDF not found: {filename}")
    return candidate


def _paper_names() -> list[str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(path.name for path in DATA_DIR.glob("*.pdf"))


def _rag() -> PaperCompareRAG:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    cloudflare_token = os.getenv("CLOUDFLARE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if account_id and cloudflare_token:
        return PaperCompareRAG(
            persist_directory=str(VECTOR_DB_DIR),
            api_key=cloudflare_token,
            account_id=account_id,
        )

    if openai_key:
        return PaperCompareRAG(
            persist_directory=str(VECTOR_DB_DIR),
            api_key=openai_key,
        )

    raise ValueError(
        "找不到 API Key，請確認環境變數或 .env 中的 CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_KEY / OPENAI_API_KEY"
    )


@mcp.tool()
def list_papers() -> list[dict[str, str | int]]:
    """List PDFs available in the PaperCompare data directory."""
    papers = []
    for name in _paper_names():
        path = DATA_DIR / name
        reader = PdfReader(str(path))
        papers.append({"filename": name, "pages": len(reader.pages)})
    return papers


@mcp.tool()
def extract_paper_text(
    filename: Annotated[str, "PDF filename returned by list_papers"],
    page_start: Annotated[int, "1-based first page to read"] = 1,
    page_end: Annotated[int, "1-based last page to read, inclusive"] | None = None,
) -> str:
    """Extract text from a page range of one PDF for inspection or citation."""
    if page_start < 1:
        raise ValueError("page_start must be at least 1")
    path = _pdf_path(filename)
    reader = PdfReader(str(path))
    last_page = page_end or len(reader.pages)
    if last_page < page_start or last_page > len(reader.pages):
        raise ValueError(f"page range must be between 1 and {len(reader.pages)}")

    sections = []
    for page_number in range(page_start - 1, last_page):
        text = reader.pages[page_number].extract_text() or ""
        sections.append(f"--- {filename}, page {page_number + 1} ---\n{text}")
    return "\n\n".join(sections)


@mcp.tool()
def index_papers(
    filenames: Annotated[
        list[str] | None,
        "PDF filenames to index; omit to index every PDF in the data directory",
    ] = None,
) -> dict[str, object]:
    """Process selected PDFs and rebuild the Chroma vector index."""
    try:
        print("[MCP] 開始執行 index_papers", file=sys.stderr, flush=True)

        names = filenames if filenames is not None else _paper_names()
        print(f"[MCP] 準備處理檔案：{names}", file=sys.stderr, flush=True)

        if not names:
            raise ValueError("No PDF files are available to index")

        paths = [str(_pdf_path(name)) for name in names]
        print(f"[MCP] PDF 路徑：{paths}", file=sys.stderr, flush=True)

        rag = _rag()
        print("[MCP] RAG 系統建立完成，開始處理 PDF", file=sys.stderr, flush=True)

        chunks = rag.process_pdfs(paths)
        print(f"[MCP] 索引完成，共 {chunks} 個片段", file=sys.stderr, flush=True)

        return {
            "indexed_files": names,
            "chunk_count": chunks,
            "vector_db_directory": str(VECTOR_DB_DIR),
        }

    except Exception as e:
        error_details = traceback.format_exc()
        print("[MCP] index_papers 發生錯誤：", flush=True)
        print(error_details, flush=True)

        return {
            "error": str(e),
            "traceback": error_details,
        }


@mcp.tool()
def compare_papers(
    query: Annotated[str, "Question or comparison request about the indexed papers"],
    use_audit: Annotated[
        bool, "Whether to run AuditAgent fact-checking on the draft answer"
    ] = True,
) -> dict[str, object]:
    """Answer a question using the persisted cross-paper vector index."""
    if not query.strip():
        raise ValueError("query must not be empty")

    if not VECTOR_DB_DIR.exists():
        raise RuntimeError("No vector index exists. Call index_papers first.")

    try:
        rag = _rag()
        rag.vectorstore = Chroma(
            persist_directory=str(VECTOR_DB_DIR),
            embedding_function=rag.embeddings,
        )

        if use_audit:
            audited = rag.generate_audited_comparison(query)
            draft_answer = audited["draft_answer"]
            answer = audited["audited_answer"]
            audit_report = audited["audit_report"]
            sources = audited["sources"]
        else:
            draft_answer, sources = rag.generate_comparison_matrix(query)
            answer = draft_answer
            audit_report = None

        citations = [
            {
                "filename": document.metadata.get("source_file", "unknown"),
                "page": int(document.metadata.get("page", 0)) + 1,
                "excerpt": document.page_content[:500],
            }
            for document in sources
        ]
        return {
            "answer": answer,
            "draft_answer": draft_answer,
            "audit_report": audit_report,
            "citations": citations,
        }
    except Exception as e:
        return {
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")