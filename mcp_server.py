"""MCP server that exposes the CRM and email functions as tools for the agent.

Uses the official MCP Python SDK, which includes the FastMCP decorator API.
Normally the agent starts this itself (stdio). Optional HTTP mode, which makes
tool calls faster:   python mcp_server.py --http
then set MCP_URL=http://127.0.0.1:8000/mcp before starting the app.
Do not print() to stdout here: stdio mode uses stdout for the protocol.

The agent starts this file as a child process that does NOT inherit your .env, so the .env is
loaded here, before the tools are imported (SENDER_NAME, EMAIL_WRITER, HubSpot token, ...).
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from mcp.server.fastmcp import FastMCP  # noqa: E402

import crm_tools  # noqa: E402
import email_tools  # noqa: E402

mcp = FastMCP(
    "HubSpot Sales CRM", host="127.0.0.1", port=8000,
    instructions="Live HubSpot CRM tools plus personalised follow-up email drafts. "
                 "Email sending is simulated. Write tools need user confirmation.",
)

for _fn in crm_tools.ALL_TOOLS + email_tools.ALL_TOOLS:
    mcp.tool()(_fn)

if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
