---
name: vespa-application-schemas
description: The schemas, fields and rank profiles of this Vespa application, with notes from its authors. Use this when writing queries against this application.
---

# Querying this application

Query this application using [YQL](https://docs.vespa.ai/en/reference/querying/yql.html) at `/search/`.

Each schema below links to its fields, field sets and rank profiles. Read it before querying the schema.

## Schema `product`

Details: `/skills/v1/schemas/product/`

## Schema `user`

Details: `/skills/v1/schemas/user/`


# Schema `product`

## Fields

- `title_embedding` (tensor<float>(x[384]); index, attribute)
  To search, use `embed(embedder, @input)`
- `colbert` (tensor<int8>(token{},v[16]); attribute)
  To search, use `embed(colbert, @input)`
- `title_tokens` (tensor<float>(d0[96]); attribute)
  To search, use `embed(tokenizer, @input)`
- `text_tokens` (tensor<float>(d0[256]); attribute)
  To search, use `embed(tokenizer, @input)`
- `locale` (string; not searchable)
- `id` (string; index; match: word)
- `title` (string; index; match: text)
- `bullets` (array<string>; index; match: text)
- `description` (string; index; match: text)
- `brand` (string; index, attribute; match: text)
- `color` (string; index, attribute; match: text)
- `has_description` (bool; attribute)
- `tenant_id` (string; attribute; match: word)
- `title_embedding_precomputed` (tensor<float>(x[384]); attribute)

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
- `bm25_tuned`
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
- `hybrid_rrf`
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`)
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
- `semantic`
  - Input `query(q)` (`tensor<float>(x[384])`)
- `bm25_k15_b075`
