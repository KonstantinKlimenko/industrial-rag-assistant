import unittest

from industrial_rag_assistant.rag.embeddings import embed_text


class TestEmbeddings(unittest.TestCase):
    def test_embed_text_returns_vector(self) -> None:
        vector = embed_text("Перед входом нужно надеть защитную каску")

        self.assertIsInstance(vector, list)
        self.assertEqual(len(vector), 1024)
        self.assertIsInstance(vector[0], float)


if __name__ == "__main__":
    unittest.main()
