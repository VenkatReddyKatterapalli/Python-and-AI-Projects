import unittest
from fastapi.testclient import TestClient
from traceserve.app import make_app

class APITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(make_app("mock", "test-key", observability=False))
        self.headers = {"X-API-Key": "test-key"}

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_unauthorized(self):
        response = self.client.post("/v1/summarize", json={"text": "A document"})
        self.assertEqual(response.status_code, 401)

    def test_summary(self):
        response = self.client.post("/v1/summarize", headers=self.headers,
                                    json={"text": "one two three", "max_words": 10})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"], "one two three")
        self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])

    def test_length_and_blank_validation(self):
        for payload in [{"text": " "}, {"text": ""}, {"text": "x"*12001}, {"text": "ok", "max_words": 1}]:
            self.assertEqual(self.client.post("/v1/summarize", headers=self.headers, json=payload).status_code, 422)

    def test_unique_request_ids(self):
        responses = [self.client.get("/health") for _ in range(2)]
        self.assertNotEqual(responses[0].headers["X-Request-ID"], responses[1].headers["X-Request-ID"])

    def test_production_requires_key(self):
        with self.assertRaises(ValueError):
            make_app("mock", "", environment="production")

    def test_live_requires_key(self):
        with self.assertRaises(ValueError):
            make_app("openai", "")
