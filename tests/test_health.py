import unittest

from fastapi.testclient import TestClient

from industrial_rag_assistant.api.main import app


class TestHealth(unittest.TestCase):
    def test_health_check_returns_ok(self) -> None:
        client = TestClient(app)

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
