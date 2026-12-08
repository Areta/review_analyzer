# Review Analyzer

A learning project: automatically find the main topics in customer reviews.

**Status:** Stage 2 of 6 (embeddings, clustering, LLM naming). The sample data in `data/sample_reviews.csv`
is synthetic (40 short reviews written for testing). Replace it with a real open dataset to get real insights.

## What it does (planned pipeline)

1. **Data (pandas):** load and clean reviews. ✅
2. **Embeddings:** turn each review into a vector (local model via Ollama). ✅
3. **Clustering:** group similar reviews with KMeans, choose K by silhouette score. ✅
4. **LLM naming:** an LLM names each cluster and returns validated JSON. ✅
5. **RAG + UI:** ask questions like "what do users complain about in billing?" ⏳
6. **Docker:** run everything with one command. ⏳

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

ollama pull nomic-embed-text      # embedding model
python run_stage1.py              # run on the sample data
```

No Ollama? Use the offline fallback (less accurate, it only matches shared words):

```bash
python run_stage1.py --backend tfidf
```

Use your own data (a CSV with a column of review texts):

```bash
python run_stage1.py --data data/my_reviews.csv --column review_text
```

Name the clusters with a local LLM (run Stage 1 first):

```bash
ollama pull qwen3.5:4b            # or any chat model you have
python run_stage2.py --model qwen3.5:4b
python run_stage2.py --check-sample   # sample data only: compare with the known topics
```

Run tests:

```bash
python -m pytest
```

## Project structure

```
analyzer/embeddings.py    texts -> vectors
analyzer/clustering.py    choose K, cluster, show representative reviews
analyzer/labeling.py      LLM names clusters, JSON validation + retries
run_stage1.py             embeddings + clustering
run_stage2.py             LLM cluster names
tests/                    unit tests
data/                     input data
results/                  output (clusters.csv, not committed)
```

## Limitations

- Sample data is tiny and synthetic; results on it only show that the pipeline works.
- KMeans needs K chosen in advance and prefers round, similar-sized clusters.
- Silhouette score can be unreliable on small datasets, so always read the clusters.
- Cluster names come from a small local LLM and can be wrong; clusters flagged `is_mixed` need a manual check.
- Names are generated one cluster at a time, so earlier names influence later ones.