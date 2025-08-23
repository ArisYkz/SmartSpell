import unittest
import json
from part1_spellcheck.api import app


class TestSpellCheckerAPI(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()

    def test_home_endpoint(self):
        res = self.app.get("/")
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn("available_strategies", data)
        self.assertIn("Hybrid", data["available_strategies"])

    def test_spellcheck_default(self):
        res = self.app.post("/spellcheck", json={"text": "the crt"})
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data["strategy"], "Hybrid")
        self.assertEqual(data["results"][0]["word"], "the")
        self.assertEqual(data["results"][1]["word"], "crt")
        self.assertFalse(data["results"][1]["correct"])
        self.assertTrue(len(data["results"][1]["suggestions"]) > 0)

    def test_spellcheck_edit_distance(self):
        res = self.app.post("/spellcheck", json={"text": "the crt", "strategy": "Edit Distance"})
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data["strategy"], "Edit Distance")

    def test_spellcheck_bigram(self):
        res = self.app.post("/spellcheck", json={"text": "the crt", "strategy": "Bigram"})
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data["strategy"], "Bigram")

    def test_invalid_strategy(self):
        res = self.app.post("/spellcheck", json={"text": "the crt", "strategy": "Invalid"})
        self.assertEqual(res.status_code, 400)
        data = json.loads(res.data)
        self.assertIn("Invalid strategy", data["error"])


if __name__ == "__main__":
    unittest.main()
