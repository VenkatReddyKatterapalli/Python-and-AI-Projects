"""Run a read-only, local MCP policy server over standard I/O."""
from mcp.server.fastmcp import FastMCP
from .policies import policy_lookup

server = FastMCP("OpsPilot Policy Service")

@server.tool()
def get_support_policy(category: str) -> str:
    """Retrieve the synthetic support policy for a ticket category."""
    return policy_lookup(category)

if __name__ == "__main__":
    server.run(transport="stdio")
