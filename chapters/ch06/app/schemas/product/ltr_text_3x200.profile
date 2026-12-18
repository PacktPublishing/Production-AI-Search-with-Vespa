rank-profile ltr_text_3x200 inherits features {
    # The same learned second phase as `ltr_text`, with two hundred trees:
    # one more point on the curve that shows how much the model's size
    # matters. Everything but the model file is identical: the same fifty
    # features, the same top 400 rescored, the same zero-candidate global
    # phase, so a difference in quality between this profile and `ltr_text`
    # is the model's and nothing else.
    #
    # `lightgbm(...)` reads the model file from `models/` in the package,
    # and the model maps its inputs to rank features by name, so the names
    # the training run logged must be names this profile computes.
    # `ltr_score` is also returned as a match-feature, next to `lexical` and
    # `vector`, so a result shows what the model said about it.

    function ltr_score() {
        expression: lightgbm("ltr_text_3x200.json")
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
