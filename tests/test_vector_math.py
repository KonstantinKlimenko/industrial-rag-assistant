import unittest

from industrial_rag_assistant.rag.vector_math import cosine_similarity


class TestVectorMath(unittest.TestCase):
    def test_cosine_similarity_one_for_same_direction(self) -> None:
        similarity = cosine_similarity([1.0, 0.0], [2.0, 0.0])

        self.assertAlmostEqual(similarity, 1.0)

    def test_cosine_similarity_returns_zero_for_orthogonal_vectors(self) -> None:
        similarity = cosine_similarity([1.0, 0.0], [0.0, 1.0])

        self.assertAlmostEqual(similarity, 0.0)

    def test_cosine_similarity_rejects_vectors_with_different_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "same length"):
            cosine_similarity([1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main()
