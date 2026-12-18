_Returned hits that carry no judgement for their query, counted per query: in
the top ten, and ranked above the first judged relevant hit (over the queries
where one was returned). Every score in this book counts an unjudged hit as not
relevant; these say how many there are, not whether they are relevant._

| run | queries | unjudged in the top ten: mean | median | queries with any | queries with a relevant hit returned | unjudged above the first relevant: mean | median | queries with any |
|---|---|---|---|---|---|---|---|---|
| ltr_text | 735 | 4.45 | 4 | 636 | 715 | 2.84 | 0 | 176 |
| ltr_text_d6 | 735 | 4.73 | 5 | 652 | 715 | 3.43 | 0 | 190 |

Against ltr_text, the per-query difference (a positive one means more unjudged
hits), 95% interval over 2000 resamples:

```
ltr_text_d6   in the top ten +0.275 [+0.200, +0.351], real   above the first relevant +0.585 [+0.034, +1.215], real
```

The second bracket is over the queries where both runs returned a judged
relevant hit: ltr_text_d6 715.

