rank-profile ltr_text inherits features {
    # A learned second phase over the text features only: a gradient-boosted
    # decision tree (LightGBM, trained with lambdarank) that reads fifty of
    # the features the `features` profile computes and turns them into one score.
    # It is the model a production shop would teach first, from features the
    # engine already has.
    #
    # The first phase is inherited unchanged, so the same candidates reach
    # the model, and the model rescores the top 400 of them. The global phase
    # is set to zero candidates and `secondPhase`, so the order a query sees
    # is the model's, with nothing after it.
    #
    # Chapter 6's learned second phase, carried unchanged and served here as
    # the contrast row: the same model on the same corpus with the reranker
    # fields present, whose numbers this chapter cites from chapter 6 rather
    # than re-measures.
    #
    # This is the shape the chapter serves: three leaves per tree, one
    # hundred trees.
    # `lightgbm(...)` reads the model file from `models/` in the package,
    # and the model maps its inputs to rank features by name, so the names
    # the training run logged must be names this profile computes.
    # `ltr_score` is also returned as a match-feature, next to `lexical` and
    # `vector`, so a result shows what the model said about it.

    function ltr_score() {
        expression: lightgbm("ltr_text.json")
    }

    match-features {
        lexical
        vector
        ltr_score
    }

    second-phase {
        rerank-count: 400
        expression: ltr_score
    }

    global-phase {
        rerank-count: 0
        expression: secondPhase
    }
}
