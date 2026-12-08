import numpy as np
import pytest
from sklearn.datasets import make_blobs

from analyzer.labeling import (
    ClusterLabel,
    build_prompt,
    extract_json,
    label_all_clusters,
    label_cluster,
    pick_examples,
)

GOOD = '{"name": "Billing issues", "description": "Payment problems.", "is_mixed": false}'


def test_extract_json_handles_think_block_and_fences():
    reply = "<think>let me think...</think>\n```json\n" + GOOD + "\n```"
    assert extract_json(reply)["name"] == "Billing issues"


def test_extract_json_raises_when_no_json():
    with pytest.raises(ValueError):
        extract_json("I cannot help with that")


def test_label_cluster_retries_after_bad_reply():
    replies = iter(["not json", '{"name": "x"}', GOOD])   # bad, invalid schema, good
    label = label_cluster(lambda p: next(replies), "prompt", max_retries=3)
    assert isinstance(label, ClusterLabel) and label.name == "Billing issues"


def test_label_cluster_gives_up_after_max_retries():
    with pytest.raises(RuntimeError):
        label_cluster(lambda p: "garbage", "prompt", max_retries=2)


def test_pick_examples_returns_unique_texts_from_the_cluster():
    vectors, true = make_blobs(n_samples=30, centers=2, random_state=0)[:2]
    texts = [f"review {i}" for i in range(30)]
    ex = pick_examples(texts, vectors, true, cluster_id=0)
    assert len(ex) == len(set(ex)) == 7
    members = {texts[i] for i in np.where(true == 0)[0]}
    assert set(ex) <= members


def test_build_prompt_mentions_used_names():
    prompt = build_prompt(["a", "b"], size=5, used_names=["Billing issues"])
    assert "Billing issues" in prompt and "5 reviews" in prompt


def test_label_all_clusters_passes_used_names_forward():
    vectors, labels = make_blobs(n_samples=30, centers=2, random_state=0)[:2]
    texts = [f"review {i}" for i in range(30)]
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        n = len(prompts)
        return f'{{"name": "Topic {n}", "description": "d", "is_mixed": false}}'

    result = label_all_clusters(texts, vectors, labels, fake_llm)
    assert set(result) == {0, 1}
    assert "Topic 1" in prompts[1]          # second call knows the first name