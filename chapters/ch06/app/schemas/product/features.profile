rank-profile features inherits hybrid_rrf {
    # Not a ranker: a logging profile. Its job is to compute and hand back
    # the fifty rank features its `match-features` block names, for any
    # candidate the engine scores, so a ranking function can be learned from
    # them. Ordering is not what is logged, so the inherited first phase and
    # global phase are left as they are.
    #
    # A profile computes only the features its `match-features` name, and
    # that is the point of listing them: every name below costs the engine
    # work on every candidate, so a model can only be given what is written
    # here, and a deployed model reads these names back out by exact match.
    #
    # They fall into five groups, in the order they are written:
    #   - four BM25 scores, one per text field (title, bullets, description,
    #     brand), through the small functions just below;
    #   - Vespa's four native* aggregates (nativeRank and its field-match,
    #     proximity and attribute-match parts);
    #   - twenty-four fieldMatch(title) features describing how the query lines up
    #     with the title: completeness, proximity, earliness, ordering, gaps,
    #     occurrence counts and the rest, plus three fieldMatch(description)
    #     features;
    #   - element-level completeness over the bullets, a textSimilarity
    #     family over the title, and plain match indicators for each field,
    #     with the number of query terms;
    #   - the first phase's own two signals, `lexical` and `vector`, which
    #     `hybrid_rrf` defines and this profile inherits.
    #
    # `bm25(title)`'s k1 and b are not set again here: they come from
    # `bm25_tuned`, which `hybrid_rrf` inherits from.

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

    function title_score()       { expression: bm25(title) }
    function bullets_score()     { expression: bm25(bullets) }
    function description_score() { expression: bm25(description) }
    function brand_score()       { expression: bm25(brand) }

    match-features {
        title_score
        bullets_score
        description_score
        brand_score
        nativeRank
        nativeFieldMatch
        nativeProximity
        nativeAttributeMatch
        fieldMatch(title)
        fieldMatch(title).proximity
        fieldMatch(title).unweightedProximity
        fieldMatch(title).absoluteProximity
        fieldMatch(title).completeness
        fieldMatch(title).queryCompleteness
        fieldMatch(title).fieldCompleteness
        fieldMatch(title).earliness
        fieldMatch(title).longestSequence
        fieldMatch(title).longestSequenceRatio
        fieldMatch(title).orderness
        fieldMatch(title).outOfOrder
        fieldMatch(title).gaps
        fieldMatch(title).gapLength
        fieldMatch(title).head
        fieldMatch(title).tail
        fieldMatch(title).segments
        fieldMatch(title).occurrence
        fieldMatch(title).weightedOccurrence
        fieldMatch(title).significantOccurrence
        fieldMatch(title).significance
        fieldMatch(title).importance
        fieldMatch(title).relatedness
        fieldMatch(title).matches
        fieldMatch(description).completeness
        fieldMatch(description).proximity
        fieldMatch(description).earliness
        elementCompleteness(bullets).completeness
        elementCompleteness(bullets).queryCompleteness
        elementCompleteness(bullets).fieldCompleteness
        textSimilarity(title).score
        textSimilarity(title).proximity
        textSimilarity(title).order
        textSimilarity(title).queryCoverage
        textSimilarity(title).fieldCoverage
        matches(title)
        matches(bullets)
        matches(description)
        matches(brand)
        queryTermCount
        lexical
        vector
    }
}
