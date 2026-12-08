"""Stage 2: name the clusters from Stage 1 with an LLM.

Run Stage 1 first (it creates results/clusters.csv and results/vectors.npy).

Usage:
    python run_labeling.py
    python run_labeling.py --model qwen3.5:4b
    python run_labeling.py --check-sample     # compare clusters with the known sample topics
"""
import argparse
import json

import numpy as np
import pandas as pd

from analyzer.labeling import label_all_clusters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", default="results/clusters.csv")
    parser.add_argument("--vectors", default="results/vectors.npy")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--out", default="results/clusters_named.csv")
    parser.add_argument("--check-sample", action="store_true",
                        help="Only for data/sample_reviews.csv: 10 reviews per topic, in order")
    args = parser.parse_args()

    df = pd.read_csv(args.clusters)
    vectors = np.load(args.vectors)
    labels = df["cluster"].to_numpy()

    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=args.model, temperature=0)
    llm_call = lambda prompt: llm.invoke(prompt).content

    print(f"Using model {args.model} to name {len(set(labels))} clusters...")

    named = label_all_clusters(df["text"], vectors, labels, llm_call)
    print(f"Named {len(named)} clusters, saving to {args.out}...")
    
    # Keep the original file untouched: write a NEW file with extra columns
    df["cluster_name"] = df["cluster"].map(lambda c: named[c].name)
    df["cluster_description"] = df["cluster"].map(lambda c: named[c].description)
    df["cluster_is_mixed"] = df["cluster"].map(lambda c: named[c].is_mixed)
    df.to_csv(args.out, index=False)

    mapping = {str(cid): lab.model_dump() for cid, lab in named.items()}
    with open("results/cluster_names.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print("Cluster names:")
    for cid, lab in named.items():
        size = int((labels == cid).sum())
        flag = "  [MIXED, check manually]" if lab.is_mixed else ""
        print(f"  {cid}: {lab.name} ({size} reviews){flag}\n     {lab.description}")
    print(f"\nSaved {args.out} and results/cluster_names.json")

    if args.check_sample:
        print("\nClusters vs. real sample topics (rows = clusters, columns = topic 0-3):")
        print(pd.crosstab(df["cluster"], df.index // 10))


if __name__ == "__main__":
    main()