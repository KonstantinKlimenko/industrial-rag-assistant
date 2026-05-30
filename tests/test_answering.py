import unittest

from industrial_rag_assistant.rag.answering import build_draft_answer, build_rag_prompt
from industrial_rag_assistant.rag.schemas import DocumentChunk


class TestAnswering(unittest.TestCase):
    def test_build_draft_answer_uses_found_context(self) -> None:
        chunks = [
            DocumentChunk(
                text="Перед входом надо надеть защитную каску.",
                source="manual.txt",
                chunk_index=0,
            )
        ]

        answer = build_draft_answer(
            query="Что нужно надеть перед входом?",
            chunks=chunks,
        )

        self.assertIn("Что нужно надеть перед входом?", answer)
        self.assertIn("защитную каску", answer)

    def test_build_draft_answer_handles_empty_context(self) -> None:
        answer = build_draft_answer(query="Какой порядок работ?", chunks=[])

        self.assertIn("Не удалось найти", answer)

    def test_build_rag_prompt_includes_context_sources_and_question(self) -> None:
        chunks = [
            DocumentChunk(
                text="Перед входом необходимо надеть защитную каску.",
                source="manual.txt",
                chunk_index=0,
            )
        ]

        prompt = build_rag_prompt(
            query="Что нужно надеть перед входом?",
            chunks=chunks,
        )

        self.assertIn("AI-ассистент", prompt)
        self.assertIn("manual.txt", prompt)
        self.assertIn("chunk: 0", prompt)
        self.assertIn("защитную каску", prompt)
        self.assertIn("Что нужно надеть перед входом?", prompt)
        self.assertIn("Не выдумывай факты", prompt)


if __name__ == "__main__":
    unittest.main()
