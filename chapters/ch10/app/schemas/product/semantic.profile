rank-profile semantic {
    explanation {
        Vector ranking alone: the listings whose title vectors sit closest to the query's, for when the query's words and the titles' differ
        @input query(q) The query's vector, from the same embedder as the titles; it must be made with the embedder's instruction in front of the words, exactly embed(embedder, "Represent this sentence for searching relevant passages: <the words>"); without that sentence the vector lands where the model does not expect it, and no error says so
    }
    # The query vector arrives as an input rather than being computed here: the
    # container encodes it once per request, not once per document.
    inputs {
        query(q) tensor<float>(x[384])
    }
    first-phase {
        expression: closeness(field, title_embedding)
    }
    match-features {
        closeness(field, title_embedding)
        distance(field, title_embedding)
    }
}
