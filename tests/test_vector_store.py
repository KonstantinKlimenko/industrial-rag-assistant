import unittest

from industrial_rag_assistant.rag.schemas import DocumentChunk
from industrial_rag_assistant.rag.vector_store import build_point_id


class TestVectorStore(unittest.TestCase):
    def test_build_point_id_is_stable_for_same_chunk(self) -> None:
        chunk = DocumentChunk(
            text="Перед входом нужно надеть каску",
            source="manual.txt",
            chunk_index=0,
        )

        first_id = build_point_id(chunk)
        second_id = build_point_id(chunk)

        self.assertEqual(first_id, second_id)

    def test_build_point_id_changes_for_different_chunk_index(self) -> None:
        first_chunk = DocumentChunk(
            text="Перед входом нужно надеть каску",
            source="manual.txt",
            chunk_index=0,
        )
        second_chunk = DocumentChunk(
            text="Перед входом нужно надеть каску",
            source="manual.txt",
            chunk_index=1,
        )

        self.assertNotEqual(
            build_point_id(first_chunk),
            build_point_id(second_chunk),
        )


if __name__ == "__main__":
    unittest.main()
