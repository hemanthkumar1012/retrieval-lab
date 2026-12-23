# Fine-tuning the embedding model

**Result.** Training `bge-small-en-v1.5` on SciFact's training questions improved search on questions it had not
seen and did no harm on a second subject. The default model stays the original one, for the reasons below.

One run, seed 17, 23 December 2026, on a free GitHub runner with two threads: 39 minutes, no GPU, no cost.
The full record is in [`train/runs/bge-small-scifact.json`](../train/runs/bge-small-scifact.json).

## Results, nDCG@10

Measured through the app with the int8 models it would run. The interval is a 95% paired bootstrap over questions.

| test | retrieval | original | tuned | difference | interval |
|---|---|---|---|---|---|
| SciFact, 300 unseen questions | vectors only | 0.699 | **0.721** | +0.022 | +0.007 to +0.038 |
| | hybrid | 0.711 | **0.727** | +0.015 | +0.004 to +0.027 |
| | hybrid + rerank | 0.717 | 0.724 | +0.007 | -0.001 to +0.015 |
| NFCorpus, 323 questions on food and health | vectors only | 0.334 | 0.342 | +0.009 | +0.000 to +0.017 |
| | hybrid | 0.359 | 0.361 | +0.002 | -0.003 to +0.008 |
| | hybrid + rerank | 0.363 | 0.365 | +0.002 | -0.003 to +0.007 |

| this repo's 500 questions, hybrid + rerank | original | tuned |
|---|---|---|
| right place first | 247 of 282 | 246 of 282 |
| wrongly refused | **0** | **5** |

## Why it is not the default

1. **It refuses too much with the present setting.** Training moves the similarity scores, and `MIN_DENSE_SCORE=0.5`
   was chosen for the original model. Five answerable questions were refused. It needs its own threshold, chosen on
   new questions, since these have now been looked at.
2. **The gain is on scientific claims.** On the handbook and Wikipedia questions there is none, and with the reranker
   on, which is the default, the gain on SciFact is within noise too.
3. **SciFact is CC BY-NC 2.0**, so the model should be treated as non-commercial.
4. **One seed.** The interval covers the choice of questions, not the luck of a training run.

## Keeping the test honest

SciFact's own split has overlaps, which `train/data.py` removes before training:

| check | found |
|---|---|
| training questions worded almost like a test question (80% of words in common) | 72 of 809, dropped |
| remaining training pairs whose answer document also answers a test question | 213, dropped |
| pairs left, of 919 | 622: 559 to train, 63 to validate |
| hard negatives that answer a test question | 35, kept. That pushes them away, so it is more likely to lower the test score than raise it |

- Hard negatives come from BM25 with training questions only. Some may be answers nobody marked.
- Training and validation share no question and no answer document. The epoch was picked on validation (0.828 before
  training, 0.850 after epoch 3). That is only 60 questions.
- Settings were fixed before the run. The test split was scored once.
- What the original model was trained on is not fully public, so an earlier contact with this data cannot be ruled out.

**Export.** 384 dimensions as before, 33.8 MB. Similarity between int8 and the trained weights: mean
0.9748, lowest 0.9584. Validation nDCG@10 is 0.8356 after
quantisation, against 0.850 before.

## Using it, and going back

```bash
# Actions -> train -> Run workflow builds it and attaches it to the run. Or locally:
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r train/requirements.txt
make train

python -m app.index build bge-small-scifact      # a second index, the first one is not touched
EMBED_MODEL=bge-small-scifact                    # switches the question model and the index together
python -m bench.quality_bench                    # choose MIN_DENSE_SCORE again first
EMBED_MODEL=                                     # back to the original
python -m app.index drop bge-small-scifact
```

A document replaced while one model is active loses its rows in the other index. Run `build` again before switching.

## Looked at and not built

The brief asked for these only if the measurements support them.

| idea | what the numbers say |
|---|---|
| ColBERT (a vector per word) | The right place is already in the top 5 for 98% of answerable questions, and it needs many times the storage of a free database |
| Splitting a question into parts | All 8 handbook questions that need several places already find every one. Too few to justify more model calls |
| Images and scans | There is no such document in the collections and no question set to measure it with |
| Learning from clicks | There is no user feedback yet, and collecting it needs consent and a privacy note first |
