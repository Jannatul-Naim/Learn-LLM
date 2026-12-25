"""Chapter 17.7 — Expose our tools through the Model Context Protocol (MCP).

MCP is an open standard so ANY compatible client (Claude Desktop, IDEs, other agents) can discover
and call your tools — write the tool once, use it everywhere. This uses the official Python SDK (v2).

    python ch17_agents/03_mcp_server.py                         # stdio transport (for desktop clients)
    python ch17_agents/03_mcp_server.py --http --port 8765      # streamable HTTP transport
    python ch17_agents/03_mcp_server.py --list                  # just print the tool list

Example client config (Claude Desktop's claude_desktop_config.json, "mcpServers" section):
    "novamart": {"command": "python", "args": ["<full path>/ch17_agents/03_mcp_server.py"]}
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer

from novamart_tools import calculate, check_return_eligibility, get_order, init_db, search_handbook

server = MCPServer("novamart-support", instructions="Tools for NovaMart customer support: orders, returns, policies.")

# Register the SAME python functions the agent uses (read-only tools only; side effects stay in-app).
for t in [search_handbook, get_order, check_return_eligibility, calculate]:
    server.tool(name=t.name, description=t.description)(t.fn)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    init_db()
    if args.list:
        for t in asyncio.run(server.list_tools()):
            print(f"- {t.name}: {t.description.splitlines()[0]}\n  input schema: {t.input_schema}")
        result = asyncio.run(server.call_tool("check_return_eligibility", {"order_id": "NM-1001"}))
        print("\ncall_tool check_return_eligibility(NM-1001) ->", result)
    elif args.http:
        server.run(transport="streamable-http", port=args.port)
    else:
        server.run()
