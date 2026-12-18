rank-profile first_stage inherits hybrid_rrf {
    # The engine's average field length is a moving average once an index holds
    # more than 100,000 documents, so on this catalogue (101,341) it depends on
    # the order in which documents were written. The learned model reads these
    # BM25 scores from a log; pinning the four averages makes the BM25 columns
    # the same on every feed. The values are the engine's on one feed of this
    # catalogue.
    rank-properties {
        bm25(title).averageFieldLength: 17.44063547195666
        bm25(bullets).averageFieldLength: 101.3920608535558
        bm25(description).averageFieldLength: 77.84374896455833
        bm25(brand).averageFieldLength: 1.454900981125598
    }

    # Chapter 5's fused first phase, given a name of its own. Candidates
    # still come from the union of the keyword and nearest-neighbour arms,
    # and `hybrid_rrf`'s first phase (`lexical / (1 + lexical) + vector`)
    # still scores every one of them; what this profile removes is the
    # reciprocal-rank-fusion global phase, whose reranking would otherwise
    # decide the final order.
    #
    # The global phase is set to zero candidates and its expression to the
    # first phase's own score, so the order a query sees is the first
    # phase's, with nothing after it. That makes this the plain baseline the
    # learned profiles below are compared against: the same candidates, the
    # same cheap score, no second phase.
    global-phase {
        rerank-count: 0
        expression: firstPhase
    }
}
