Answerable questions: 42. Evidence hit@k = a chunk containing the exact evidence sentence is in the top k.

| Retriever | Evidence hit@1 | hit@3 | hit@6 | hit@10 | MRR@10 | Right doc in top 6 |
|---|---|---|---|---|---|---|
| bm25 | 48% | 62% | 67% | 76% | 0.56 | 95% |
| dense | 17% | 36% | 60% | 69% | 0.30 | 93% |
| hybrid | 43% | 64% | 76% | 79% | 0.55 | 98% |
