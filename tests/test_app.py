import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag_bot.app import app, create_app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_factory_serves_packaged_templates_and_assets(self):
        instance = create_app({"TESTING": True})
        self.assertIsNot(instance, app)
        client = instance.test_client()
        for path in ("/", "/static/chat.css", "/static/chat.js"):
            with self.subTest(path=path):
                response = client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.data)
                response.close()

    def test_invalid_query_type_returns_400(self):
        response = self.client.post("/generate", json={"query": 123})
        self.assertEqual(response.status_code, 400)

    def test_backend_failure_returns_500(self):
        backend = SimpleNamespace(
            semantic_similarity_search=lambda query: (_ for _ in ()).throw(
                RuntimeError("qdrant unavailable")
            )
        )
        with patch.dict(sys.modules, {"rag_bot.rag.pipeline": backend}):
            response = self.client.post(
                "/similarity_search_query", json={"query": "question"}
            )
        self.assertEqual(response.status_code, 500)
        self.assertIn("qdrant unavailable", response.get_json()["error"])

    def test_health_reports_backend_status(self):
        backend = SimpleNamespace(
            backend_status=lambda: {
                "qdrant": "ok",
                "collection": "test",
                "collection_exists": True,
                "points": 12,
            }
        )
        with patch.dict(sys.modules, {"rag_bot.rag.pipeline": backend}):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["backend"]["points"], 12)


if __name__ == "__main__":
    unittest.main()
