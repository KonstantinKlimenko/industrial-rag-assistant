import math
import re
from collections import Counter

import numpy as np


WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    return WORD_PATTERN.findall(
        text.casefold().replace("ё", "е")
    )


class BM25Index:
    def __init__(self, texts: list[str]):
        if not texts:
            raise ValueError("Для BM25 нужен непустой список текстов")

        self.word_counts = [
            Counter(tokenize_words(text))
            for text in texts
        ]

        self.lengths = np.array([
            sum(counts.values())
            for counts in self.word_counts
        ])

        self.average_length = float(self.lengths.mean()) or 1.0
        self.document_count = len(texts)
        self.document_frequency = Counter()

        for counts in self.word_counts:
            self.document_frequency.update(counts.keys())

    def score(
        self,
        question: str,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> np.ndarray:
        scores = np.zeros(
            self.document_count,
            dtype=np.float64,
        )

        length_factor = k1 * (
            1 - b + b * self.lengths / self.average_length
        )

        for word in set(tokenize_words(question)):
            frequency = self.document_frequency[word]

            if frequency == 0:
                continue

            idf = math.log1p(
                (self.document_count - frequency + 0.5)
                / (frequency + 0.5)
            )

            term_counts = np.array([
                counts.get(word, 0)
                for counts in self.word_counts
            ])

            scores += (
                idf * term_counts * (k1 + 1)
                / (term_counts + length_factor)
            )

        return scores