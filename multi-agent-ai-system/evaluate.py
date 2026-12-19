"""Reproducible synthetic workflow regression evaluation, not model quality."""
import asyncio
import json
from langgraph.types import Command
from opspilot.graph import build_graph
from opspilot.policies import policy_lookup

TICKETS = {
    "billing": ["duplicate charge", "need a refund", "invoice issue", "payment missing", "receipt needed"],
    "access": ["forgot password", "login failed", "can't sign in", "locked out", "account access issue"],
    "technical": ["app crashes", "server error", "timeout", "UI bug", "button broken"],
    "general": ["need help", "hello there", "have a question", "where to start", "contact support"],
}

async def local_policy(category):
    return policy_lookup(category)

async def main():
    graph = build_graph(policy_tool=local_policy)
    total = routed = gated = outcomes = 0
    for category, tickets in TICKETS.items():
        for ticket in tickets:
            for approve in [True, False]:
                total += 1
                config = {"configurable": {"thread_id": str(total)}}
                paused = await graph.ainvoke({"ticket": ticket}, config)
                routed += paused["category"] == category
                gated += "__interrupt__" in paused and "status" not in paused
                final = await graph.ainvoke(Command(resume=approve), config)
                outcomes += final["status"] == ("approved" if approve else "rejected")
    print(json.dumps({"mode": "synthetic mock, local policy stub", "cases": total,
                      "routing_correct": routed, "review_gate_passed": gated,
                      "decision_correct": outcomes,
                      "routing_pct": 100*routed/total,
                      "review_gate_pct": 100*gated/total}, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
