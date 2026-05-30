import unittest

from industrial_rag_assistant.rag.retrieval import (
    search_chunks_by_keywords,
    search_chunks_by_embeddings_with_scores,
    keyword_overlap_score,
)
from industrial_rag_assistant.rag.schemas import DocumentChunk


class TestRetrieval(unittest.TestCase):
    def test_search_chunks_by_key_words_return_matching_chunks(self) -> None:
        chunks = [
            DocumentChunk(
                text="Работы на высоте требуют страховочную систему",
                source="a.txt",
                chunk_index=0,
            ),
            DocumentChunk(
                text="Перед входом нужно надеть защитную каску",
                source="a.txt",
                chunk_index=1,
            ),
            DocumentChunk(
                text="Температура оборудования записывается в журнал",
                source="a.txt",
                chunk_index=2,
            ),
        ]

        results = search_chunks_by_keywords(
            query="каску перед входом",
            chunks=chunks,
            limit=2,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_index, 1)

    def test_search_chunks_by_keywords_ignores_short_words_and_punctuation(
        self,
    ) -> None:
        chunks = [
            DocumentChunk(
                text="Работы на высоте требуют страховочную систему",
                source="a.txt",
                chunk_index=0,
            ),
            DocumentChunk(
                text="Перед входом нужно надеть защитную каску",
                source="a.txt",
                chunk_index=1,
            ),
        ]

        results = search_chunks_by_keywords(
            query="Что нужно надеть на входом?",
            chunks=chunks,
            limit=3,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_index, 1)

    def test_search_chunks_by_embeddings_with_scores_returns_scores(self) -> None:
        chunks = [
            DocumentChunk(
                text="Перед входом нужно надеть защитную каску",
                source="a.txt",
                chunk_index=0,
            ),
            DocumentChunk(
                text="Температура оборудования записывается в журнал",
                source="a.txt",
                chunk_index=1,
            ),
        ]

        results = search_chunks_by_embeddings_with_scores(
            query="Какие средства защиты нужны?",
            chunks=chunks,
            limit=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.chunk_index, 0)
        self.assertIsInstance(results[0].score, float)

    def test_keyword_overlap_score_counts_matching_words(self) -> None:
        score = keyword_overlap_score(
            query="Что есть на завтрак в понедельник?",
            text="Понедельник: Завтрак: овсянка 60г + орехи 20г + яблоко",
        )

        self.assertEqual(score, 2)


if __name__ == "__main__":
    unittest.main()
