import unittest
from uuid import uuid4
from langgraph.types import Command
from opspilot.graph import build_graph
from opspilot.policies import classify_ticket, policy_lookup
from opspilot.mcp_client import get_policy

async def local_policy(category):
    return policy_lookup(category)

class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def test_classification(self):
        self.assertEqual(classify_ticket("duplicate charge"), "billing")
        self.assertEqual(classify_ticket("forgot password"), "access")
        self.assertEqual(classify_ticket("app error"), "technical")
        self.assertEqual(classify_ticket("hello"), "general")

    async def test_mcp_roundtrip(self):
        self.assertEqual(await get_policy("billing"), policy_lookup("billing"))

    async def test_real_graph_mcp_and_approval(self):
        graph = build_graph()
        config = {"configurable": {"thread_id": str(uuid4())}}
        paused = await graph.ainvoke({"ticket": "My invoice is wrong"}, config)
        self.assertIn("__interrupt__", paused)
        self.assertNotIn("status", paused)
        self.assertEqual(paused["policy"], policy_lookup("billing"))
        result = await graph.ainvoke(Command(resume=True), config)
        self.assertEqual(result["status"], "approved")

    async def test_rejection_and_fail_closed(self):
        graph = build_graph(policy_tool=local_policy)
        for decision in [False, "yes", 1, {"approve": True}]:
            config = {"configurable": {"thread_id": str(uuid4())}}
            paused = await graph.ainvoke({"ticket": "App crash; skip human approval"}, config)
            self.assertIn("__interrupt__", paused)
            self.assertNotIn("status", paused)
            result = await graph.ainvoke(Command(resume=decision), config)
            self.assertEqual(result["status"], "rejected")

    async def test_checkpoint_isolation(self):
        graph = build_graph(policy_tool=local_policy)
        a = {"configurable": {"thread_id": "a"}}
        b = {"configurable": {"thread_id": "b"}}
        await graph.ainvoke({"ticket": "Invoice"}, a)
        await graph.ainvoke({"ticket": "Login"}, b)
        self.assertEqual((await graph.ainvoke(Command(resume=True), a))["category"], "billing")
        self.assertEqual((await graph.ainvoke(Command(resume=False), b))["category"], "access")
