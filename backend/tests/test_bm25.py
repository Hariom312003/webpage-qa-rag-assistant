from app.services.bm25 import SimpleBM25

def test_simple_bm25_exact_matches():
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "React hooks include useState, useEffect, and useDeferredValue.",
        "Error code AX-9081 occurs when database connections time out."
    ]
    bm25 = SimpleBM25(corpus)
    
    # Query for exact technical term
    scores = bm25.get_scores("useDeferredValue")
    assert scores[1] > 0.0
    assert scores[0] == 0.0
    assert scores[2] == 0.0

    # Query for error code part number
    scores_err = bm25.get_scores("AX-9081")
    assert scores_err[2] > 0.0
    assert scores_err[0] == 0.0
    assert scores_err[1] == 0.0

def test_simple_bm25_no_matches():
    corpus = [
        "Python developer tutorial for beginners.",
        "FastAPI is a modern web framework."
    ]
    bm25 = SimpleBM25(corpus)
    scores = bm25.get_scores("nonexistentterm")
    assert all(s == 0.0 for s in scores)

def test_simple_bm25_empty_corpus():
    bm25 = SimpleBM25([])
    scores = bm25.get_scores("test")
    assert len(scores) == 0


def test_common_words_alone_do_not_count_as_a_match():
    bm25 = SimpleBM25(["The hooks in React are what you should learn about."])
    assert bm25.get_scores("What is the capital of France?") == [0.0]
    assert bm25.get_scores("What should I learn?")[0] > 0
