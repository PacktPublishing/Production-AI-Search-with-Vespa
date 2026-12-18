rank-profile ltr_text_d6 inherits features {
    # The same learned second phase as `ltr_text`, with a deeper model: trees
    # limited to six splits from root to leaf (up to 63 leaves) instead of
    # three leaves, trained at a lower learning rate with a floor of rows per
    # leaf and stopped early on the validation split. It is the one deeper
    # shape the chapter measures in the engine (`evaluate.py --ranking
    # ltr_text_d6`), beside the offline depth grid it was picked from; it is
    # a comparison row, not the profile the chapter serves. Its stopping
    # point was chosen on validation, so its validation row is optimistic.
    #
    # Everything but the model file is identical to `ltr_text`: the same
    # fifty features, the same top 400 rescored, the same zero-candidate
    # global phase, so a difference in quality between this profile and
    # `ltr_text` is the model's and nothing else.
    #
    # `lightgbm(...)` reads the model file from `models/` in the package,
    # and the model maps its inputs to rank features by name, so the names
    # the training run logged must be names this profile computes.
    # `ltr_score` is also returned as a match-feature, next to `lexical` and
    # `vector`, so a result shows what the model said about it.

    function ltr_score() {
        expression: lightgbm("ltr_text_d6.json")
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
