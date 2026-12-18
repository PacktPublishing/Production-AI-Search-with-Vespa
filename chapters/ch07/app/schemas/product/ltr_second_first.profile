rank-profile ltr_second_first inherits features {
    # `ltr_second`'s model as the first phase: the same model file and the
    # same `ltr_score` function, scoring every document the union retrieval
    # lets through instead of the 400 `ltr_second`'s second phase reranks.
    # It exists to show what that placement costs: `ltr_second` reads
    # `max_sim`, ColBERT's late interaction over every title token, so this
    # profile computes MaxSim - and the model's other fifty features - for
    # every candidate, where the placement this chapter serves computes them
    # for 400. The chapter evaluates it beside `ltr_second`
    # (`evaluate.py --ranking ltr_second_first`) for quality and latency,
    # the slow tail included. It is a comparison row, not a served profile.
    #
    # The model-parity check covers `ltr_second`, not this profile: the two
    # read the same `ltr_second.json` through the same function, so what the
    # check proves about the model's score holds here; only where the score
    # is computed differs.
    #
    # No second phase: none is declared here or in the profiles this one
    # inherits from, so the first phase's score is the order. The global
    # phase is set to zero candidates and the first phase's own score, which
    # also replaces the reciprocal-rank-fusion global phase `features`
    # inherits from `hybrid_rrf`.
    #
    # `match-features` is stated, not inherited: `features` returns its
    # fifty-two logged features, `cross_logit` among them, and a returned
    # hit would then run the cross-encoder. Stated, each hit carries the
    # four `ltr_second` returns.

    function ltr_score() {
        expression: lightgbm("ltr_second.json")
    }

    match-features {
        lexical
        vector
        max_sim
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
