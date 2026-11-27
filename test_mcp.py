
import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main():

    # 設定要啟動的 MCP Server
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.pdf_mcp_server"],
    )

    # 連線到 MCP Server
    async with Client(server_params) as client:

        # 取得 Server 提供的工具
        result = await client.list_tools()

        print("\nMCP Server 連線成功！")
        print("目前提供的工具：")

        for tool in result.tools:
            print(f"- {tool.name}: {tool.description}")


asyncio.run(main())
