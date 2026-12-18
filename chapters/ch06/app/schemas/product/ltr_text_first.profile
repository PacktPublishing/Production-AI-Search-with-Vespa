rank-profile ltr_text_first inherits features {
    # The learned model as the first phase: the same model file `ltr_text`
    # serves, scoring every document the retrieval lets through rather than
    # only the top 400 of them. It exists to answer "why not rank every
    # candidate with the model?" with a measurement: the chapter evaluates it
    # beside `ltr_text` (`evaluate.py --ranking ltr_text_first`) for quality
    # and for latency, the slow tail included, and profiles two queries with it.
    # It is a comparison row, not the profile the chapter serves.
    #
    # `features` supplies the fifty rank features the model reads; with the
    # model as the first-phase expression, the engine computes all fifty for
    # every matched document, not for 400 of them. There is no second phase:
    # none is declared here or in the profiles this one inherits from, so
    # the first phase's score is the order. The global phase is set to zero
    # candidates and the first phase's own score, so nothing reorders it
    # afterwards.
    #
    # `lightgbm(...)` reads the model file from `models/` in the package, and
    # the model maps its inputs to rank features by name. `ltr_score` is
    # returned as a match-feature next to `lexical` and `vector`, as in
    # `ltr_text`; stated here so the returned hits carry those three and not
    # the fifty `features` would return.

    function ltr_score() {
        expression: lightgbm("ltr_text.json")
    }

    match-features {
        lexical
        vector
        ltr_score
    }

    first-phase {
        expression: ltr_score
    }

    global-phase {
        rerank-count: 0
        expression: firstPhase
    }
}
