# PaperCompare-AI

PaperCompare-AI can compare multiple academic PDFs with local embeddings and an
OpenAI-compatible chat model. It includes a Model Context Protocol (MCP) server
so MCP-compatible clients can inspect papers, build the vector index, and ask
cross-paper questions.

## MCP server

Install dependencies and run the server from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m mcp_servers.pdf_mcp_server
```

The server uses stdio transport. Configure the MCP client command as
`python -m mcp_servers.pdf_mcp_server` with this repository as its working
directory.

Set `OPENAI_API_KEY` for OpenAI-compatible endpoints, or set both
`CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_KEY` to use the Cloudflare AI
endpoint. PDFs are read from `data/` by default; `PAPERCOMPARE_DATA_DIR` and
`PAPERCOMPARE_VECTOR_DB_DIR` can override those directories.

### Available MCP tools

- `list_papers`: list available PDFs and page counts.
- `extract_paper_text`: extract a selected page range for inspection.
- `index_papers`: split PDFs and rebuild the Chroma vector index.
- `compare_papers`: retrieve relevant passages and generate a comparison with
  source filename, page, and excerpt citations.

Typical usage is to call `list_papers`, then `index_papers`, and finally
`compare_papers` with a question such as “compare the methods, samples, and
main findings of the papers in a table”.