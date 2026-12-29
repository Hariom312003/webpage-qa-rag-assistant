import math
import re

# Words that appear on almost any page. Matching one says nothing about whether
# the page covers the question, so they are left out of the query.
_STOPWORDS = frozenset(
    "a about an and are as at be been but by can could did do does for from had has have how i if in "
    "into is it its me my of on or our s should so than that the their them then there these they this "
    "to was we were what when where which who whom why will with would you your".split()
)


class SimpleBM25:
    """
    A lightweight, pure-Python implementation of BM25 (Best Matching 25)
    for lexical search inside page-scoped document chunks.
    """
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        
        # Tokenize corpus
        self.doc_len = []
        self.doc_freqs = []
        self.nd = {}  # term -> number of docs containing term
        
        for doc in corpus:
            tokens = self._tokenize(doc)
            self.doc_len.append(len(tokens))
            
            freqs = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.doc_freqs.append(freqs)
            
            for token in freqs:
                self.nd[token] = self.nd.get(token, 0) + 1
                
        self.avg_doc_len = sum(self.doc_len) / self.corpus_size if self.corpus_size > 0 else 0.0

    def _tokenize(self, text: str) -> list[str]:
        # Simple word tokenization (lowercase, alphanumeric words)
        # Splits on whitespace and punctuation, keeping words whole
        return re.findall(r'\b\w+\b', text.lower())

    def get_scores(self, query: str) -> list[float]:
        query_tokens = [t for t in self._tokenize(query) if t not in _STOPWORDS]
        scores = []
        for i in range(self.corpus_size):
            score = 0.0
            doc_len = self.doc_len[i]
            freqs = self.doc_freqs[i]
            for token in query_tokens:
                if token not in self.nd:
                    continue
                # Calculate IDF (using BM25 log-add-1 formulation to guarantee positive IDF)
                n_q = self.nd[token]
                idf = max(
                    math.log((self.corpus_size - n_q + 0.5) / (n_q + 0.5) + 1.0),
                    0.0001
                )
                # Calculate TF component
                f_q = freqs.get(token, 0.0)
                denom = f_q + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                tf_comp = (f_q * (self.k1 + 1.0)) / denom if denom > 0 else 0.0
                score += idf * tf_comp
            scores.append(score)
        return scores
