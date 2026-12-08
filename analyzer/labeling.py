"""Ask an LLM to name each cluster. Returns validated JSON, with retries.

The LLM is passed in as a plain function `llm_call(prompt: str) -> str`,
so this module does not depend on Ollama and is easy to test with a fake.
"""
import json
import re

import numpy as np
from pydantic import BaseModel, Field, ValidationError


class ClusterLabel(BaseModel):
    name: str = Field(description="Topic name, max 4 words")
    description: str = Field(description="One sentence about the topic")
    is_mixed: bool = Field(description="True if the reviews cover different topics")


def pick_examples(texts, vectors, labels, cluster_id, n_center=4, n_random=3, seed=42):
    """Mix of typical reviews (closest to the center) and random ones.

    Typical ones show the core of the topic, random ones show the spread.
    """
    texts = np.array(list(texts))
    idx = np.where(labels == cluster_id)[0]
    center = vectors[idx].mean(axis=0)
    order = idx[np.argsort(np.linalg.norm(vectors[idx] - center, axis=1))]

    chosen = list(order[:n_center])
    rest = [i for i in order if i not in chosen]
    rng = np.random.default_rng(seed)
    if rest:
        chosen += list(rng.choice(rest, size=min(n_random, len(rest)), replace=False))
    return [texts[i] for i in chosen]


def build_prompt(examples, size, used_names=()):
    reviews = "\n".join(f"- {t}" for t in examples)
    used = ", ".join(used_names) if used_names else "none"
    return (
        "You are analysing customer reviews that were automatically grouped by similarity.\n"
        f"This group has {size} reviews. Here are some of them:\n{reviews}\n\n"
        "Name the common topic of this group.\n"
        f"Names already used for other groups (choose a clearly different one): {used}\n\n"
        "Reply with ONLY a JSON object, no other text, with these fields:\n"
        '  "name": short topic name, max 4 words,\n'
        '  "description": one sentence about the topic,\n'
        '  "is_mixed": true if the reviews cover clearly different topics, otherwise false.'
    )


def extract_json(text):
    """Pull the first JSON object out of a model reply.

    Handles <think>...</think> blocks (some models add them) and ```json fences.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in reply")
    return json.loads(text[start : end + 1])


def label_cluster(llm_call, prompt, max_retries=3):
    """Call the LLM until it returns valid JSON that matches ClusterLabel."""
    last_error = None
    for _ in range(max_retries):
        try:
            return ClusterLabel(**extract_json(llm_call(prompt)))
        except (ValueError, ValidationError) as e:   # json errors are ValueErrors too
            last_error = e
    raise RuntimeError(f"No valid JSON after {max_retries} attempts: {last_error}")


def label_all_clusters(texts, vectors, labels, llm_call, max_retries=3):
    """Name every cluster one by one, telling the LLM which names are taken.

    Returns {cluster_id: ClusterLabel}.
    """
    result, used_names = {}, []
    for cluster_id in sorted(set(labels)):
        size = int((labels == cluster_id).sum())
        examples = pick_examples(texts, vectors, labels, cluster_id)
        prompt = build_prompt(examples, size, used_names)
        label = label_cluster(llm_call, prompt, max_retries)
        result[int(cluster_id)] = label
        used_names.append(label.name)
    return result