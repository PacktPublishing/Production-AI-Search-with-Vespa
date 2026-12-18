---
name: vespa-application-schemas
description: The schemas, fields and rank profiles of this Vespa application, with notes from its authors. Use this when writing queries against this application.
---

# Querying this application

Query this application using [YQL](https://docs.vespa.ai/en/reference/querying/yql.html) at `/search/`.

Each schema below links to its fields, field sets and rank profiles. Read it before querying the schema.

## Schema `product`

One product listing from the Amazon shopping queries data set (ESCI), US English: what is on sale and how its seller describes it

Details: `/skills/v1/schemas/product/`

## Schema `user`

Details: `/skills/v1/schemas/user/`


# Schema `product`

One product listing from the Amazon shopping queries data set (ESCI), US English: what is on sale and how its seller describes it

## Fields

- `title_embedding` (tensor<float>(x[384]); index, attribute): The title as a 384-number vector from the embedder; what a nearest-neighbour search looks up and what semantic and hybrid_rrf compare the query's vector with; how the query's vector q is made is said beside that input on semantic and hybrid_rrf. A nearestNeighbor statement must carry its search depth in braces in front of it, and after or the annotated term needs its own parentheses, exactly (userQuery() or ({totalTargetHits:100}nearestNeighbor(title_embedding, q))); one hundred is the least the engine honours, and without the annotation or the parentheses the engine refuses the statement as malformed
  To search, use `embed(embedder, @input)`
- `colbert` (tensor<int8>(token{},v[16]); attribute): One small vector per title token, for a late-interaction reranker that matches each query word to its closest title word; read in ranking, never searched
  To search, use `embed(colbert, @input)`
- `title_tokens` (tensor<float>(d0[96]); attribute): The title as the cross-encoder's token ids, ready for a reranker that reads the query and the title together; read in ranking, never searched
  To search, use `embed(tokenizer, @input)`
- `text_tokens` (tensor<float>(d0[256]); attribute): The title followed by the bullets as the cross-encoder's token ids, the longer input of the same reranker; read in ranking, never searched
  To search, use `embed(tokenizer, @input)`
- `locale` (string; not searchable): The listing's locale in ESCI; every document here is US English, set to en when it is indexed, so it is not a field to search on
- `id` (string; index; match: word): The listing's ASIN, ESCI's product id, unique within a locale; matched as one whole word and a filter only, so it never adds to a score
- `title` (string; index; match: text): The listing's one-line title, the cleanest text a listing has; the field the keyword rankings offered here score with BM25
- `bullets` (array<string>; index; match: text): The seller's bullet points, one string each; a keyword query searches them through the default fieldset, but the rankings offered here score the title, not these
- `description` (string; index; match: text): The seller's long description, missing on about half the listings (has_description says which); searched through the default fieldset, scored by no ranking offered here
- `brand` (string; index, attribute; match: text): The maker as ESCI records it, one value per listing; searchable as text, an attribute for grouping by maker, and a query that names it earns bm25_tuned's brand bonus. One count per brand comes from a grouping clause after the query, exactly | all(group(brand) max(<N>) each(output(count()))); without max(<N>) the engine returns ten groups however many brands there are, and no error says so. To leave a maker out, exactly !(brand contains "the maker"); brand != "the maker" is refused
- `color` (string; index, attribute; match: text): The colour as ESCI records it, in the seller's own words; searchable as text and an attribute for filtering and grouping
- `has_description` (bool; attribute): Whether the listing has a description at all, true on about half of them; a cheap filter, has_description = true
- `tenant_id` (string; attribute; match: word): The seller the listing belongs to, derived from its brand, listings with no brand under one marketplace seller; matched as a whole value, for conditions such as tenant_id in (...)
- `title_embedding_precomputed` (tensor<float>(x[384]); attribute): The title's vector computed outside the engine and fed with the listing, for an owner who embeds offline; empty unless fed, and no ranking reads it

## Field sets

- `default`: `brand`, `bullets`, `color`, `description`, `title`

## Rank profiles

- `default`
- `unranked`
- `hybrid_starved`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
- `bm25_all`
- `bm25_k06_b04`
- `bm25_tuned`: Keyword ranking for one-line titles: BM25 on the title with repeated words saturating early, a bonus when every query word is in the title and a smaller one when the brand matches
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
- `personalized_lexical`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(user_brands)` (`tensor<float>(brand{})`)
  - Input `query(w_affinity)` (`double`)
- `phased`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(qt)` (`tensor<float>(querytoken{},v[128])`)
  - Input `query(qt_cross)` (`tensor<float>(d0[32])`)
  - Input `query(w_sim)` (`double`)
  - Input `query(w_cross)` (`double`)
- `bm25_k12_b04`
- `bm25_k09_b04`
- `bm25_k06_b075`
- `bm25_k20_b04`
- `bm25_k09_b075`
- `bm25_k20_b075`
- `hybrid_linear`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(alpha)` (`double`)
- `phased_title`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(qt)` (`tensor<float>(querytoken{},v[128])`)
  - Input `query(qt_cross)` (`tensor<float>(d0[32])`)
  - Input `query(w_sim)` (`double`)
  - Input `query(w_cross)` (`double`)
- `hybrid_rrf`: Keyword and vector candidates in one list, ordered by where each sits in the keyword ranking and in the vector ranking rather than by raw score; measured best of the three offered here
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`): The query's vector, from the same embedder as the titles; it must be made with the embedder's instruction in front of the words, exactly embed(embedder, "Represent this sentence for searching relevant passages: <the words>"); without that sentence the vector lands where the model does not expect it, and no error says so
- `phased_replace`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(qt)` (`tensor<float>(querytoken{},v[128])`)
  - Input `query(qt_cross)` (`tensor<float>(d0[32])`)
- `bm25_k09_b10`
- `features`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(qt)` (`tensor<float>(querytoken{},v[128])`)
  - Input `query(qt_cross)` (`tensor<float>(d0[32])`)
- `bm25_title`
- `bm25_k06_b10`
- `explained`
  - Input `query(w_title)` (`double`)
  - Input `query(w_bullets)` (`double`)
  - Input `query(w_description)` (`double`)
  - Input `query(w_brand)` (`double`)
- `random`
- `bm25_weighted`
  - Input `query(w_title)` (`double`)
  - Input `query(w_bullets)` (`double`)
  - Input `query(w_description)` (`double`)
  - Input `query(w_brand)` (`double`)
- `bm25_k15_b10`
- `bm25_k12_b10`
- `bm25_k20_b10`
- `bm25_k12_b075`
- `bm25_k15_b04`
- `personalized`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
  - Input `query(qt)` (`tensor<float>(querytoken{},v[128])`)
  - Input `query(qt_cross)` (`tensor<float>(d0[32])`)
  - Input `query(w_sim)` (`double`)
  - Input `query(w_cross)` (`double`)
  - Input `query(user_brands)` (`tensor<float>(brand{})`)
  - Input `query(w_affinity)` (`double`)
  - Input `query(user_colours)` (`tensor<float>(colour{})`)
  - Input `query(w_colour)` (`double`)
  - Input `query(user_vector)` (`tensor<float>(x[384])`)
  - Input `query(w_vector)` (`double`)
- `semantic`: Vector ranking alone: the listings whose title vectors sit closest to the query's, for when the query's words and the titles' differ
  - Input `query(q)` (`tensor<float>(x[384])`): The query's vector, from the same embedder as the titles; it must be made with the embedder's instruction in front of the words, exactly embed(embedder, "Represent this sentence for searching relevant passages: <the words>"); without that sentence the vector lands where the model does not expect it, and no error says so
- `bm25_k15_b075`
