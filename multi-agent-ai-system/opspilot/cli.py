import argparse
import asyncio
from uuid import uuid4
from langgraph.types import Command
from .graph import build_graph

async def run(ticket: str, provider: str):
    graph = build_graph(provider)
    config = {"configurable": {"thread_id": str(uuid4())}}
    paused = await graph.ainvoke({"ticket": ticket}, config)
    print("Category:", paused["category"], "\nDraft:", paused["draft"])
    assert paused.get("__interrupt__"), "Review checkpoint missing"
    approved = (await asyncio.to_thread(input, "Approve draft? [y/N] ")).strip().lower() == "y"
    final = await graph.ainvoke(Command(resume=approved), config)
    print("Review status:", final["status"])
    print("No message was sent; this is a local demonstration.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ticket")
    parser.add_argument("--provider", choices=["mock", "openai"], default="mock")
    args = parser.parse_args()
    asyncio.run(run(args.ticket, args.provider))
