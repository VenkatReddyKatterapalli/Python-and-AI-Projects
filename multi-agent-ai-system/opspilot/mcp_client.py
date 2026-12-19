import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def get_policy(category: str) -> str:
    """Call the actual MCP tool, not a direct Python function."""
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "opspilot.mcp_server"],
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.call_tool("get_support_policy", {"category": category})
            if response.isError:
                raise RuntimeError("Policy lookup failed")
            return response.content[0].text
