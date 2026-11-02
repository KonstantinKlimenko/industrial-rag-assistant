import unittest

from industrial_rag_assistant.rag.chunker import split_text


class TestChunker(unittest.TestCase):
    def test_split_text_returns_overlapping_chunks(self) -> None:
        text = "0123456789" * 5

        chunks = split_text(text, source="manual.txt", chunk_size=20, chunk_overlap=5)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text, text[:20])
        self.assertEqual(chunks[1].text, text[15:35])
        self.assertEqual(chunks[0].source, "manual.txt")
        self.assertEqual(chunks[0].chunk_index, 0)

    def test_split_text_returns_empty_list_for_blank_text(self) -> None:
        self.assertEqual(split_text("   \n\t  ", source="empty.txt"), [])

    def test_split_text_rejects_invalid_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_overlap must be smaller"):
            split_text(
                "some text", source="manual.txt", chunk_size=100, chunk_overlap=100
            )

    def test_split_text_can_keep_original_whitespace(self) -> None:
        text = "Line 1\n\n   Line 2"

        chunks = split_text(
            text,
            source="manual.txt",
            chunk_size=100,
            chunk_overlap=0,
            normalize_whitespace=False,
        )

        self.assertEqual(chunks[0].text, text)

    def test_split_starts_next_chunk_from_word_boundary(self) -> None:
        text = "alpha beta gamma delta epsilon zeta theta"

        chunks = split_text(text, source="manual.txt", chunk_size=24, chunk_overlap=8)

        self.assertEqual(chunks[0].text, "alpha beta gamma delta")
        self.assertEqual(chunks[1].text, "gamma delta epsilon")
        self.assertFalse(chunks[1].text.startswith("ta "))

    def test_split_text_handles_overlap_larger_than_actual_chunk(self) -> None:
        chunks = split_text(
            "alpha beta gamma",
            source="manual.txt",
            chunk_size=10,
            chunk_overlap=9,
        )

        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["alpha", " beta", " gamma"],
        )

if __name__ == "__main__":
    unittest.main()
