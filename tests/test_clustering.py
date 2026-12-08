import numpy as np
from sklearn.datasets import make_blobs

from analyzer.clustering import find_best_k, representative_texts


def test_find_best_k_recovers_known_clusters():
    vectors, _ = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=0)[:2]
    best_k, labels, scores = find_best_k(vectors, k_min=2, k_max=6)
    assert best_k == 3
    assert len(labels) == 90
    assert set(scores) == {2, 3, 4, 5, 6}


def test_representative_texts_returns_requested_amount():
    vectors, _ = make_blobs(n_samples=20, centers=2, random_state=0)[:2]
    texts = [f"review {i}" for i in range(20)]
    labels = np.array([0] * 10 + [1] * 10)
    result = representative_texts(texts, vectors, labels, per_cluster=3)
    assert set(result) == {0, 1}
    assert all(len(v) == 3 for v in result.values())