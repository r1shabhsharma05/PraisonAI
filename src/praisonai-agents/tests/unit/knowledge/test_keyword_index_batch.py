"""A mismatched KeywordIndex batch must fail before changing the index.

Returning IDs for documents that were never stored (or leaving a stale
document behind on a partial update) makes callers believe a batch was
indexed when part of it was silently dropped.
"""

import pytest

from praisonaiagents.errors import PraisonAIError
from praisonaiagents.knowledge.index import KeywordIndex

TEXTS = ["alpha guide", "beta guide"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ids": ["a"]},
        {"ids": ["a", "b", "c"]},
        {"metadatas": [{}]},
        {"metadatas": [{}, {}, {}]},
        {"ids": ["a", "b"], "metadatas": [{}]},
    ],
)
def test_mismatched_batch_is_rejected_without_storing_anything(kwargs):
    index = KeywordIndex()

    with pytest.raises(ValueError, match="same length as texts") as raised:
        index.add_documents(TEXTS, **kwargs)

    assert isinstance(raised.value, PraisonAIError)

    assert index.stats().document_count == 0
    assert index.query("alpha beta") == []


def test_failed_update_leaves_both_old_documents_intact():
    index = KeywordIndex()
    index.add_documents(["oldalpha guide", "oldbeta guide"], ids=["a", "b"])

    with pytest.raises(ValueError, match="same length as texts"):
        index.add_documents(
            ["newalpha guide", "newbeta guide"], ids=["a", "b"], metadatas=[{}]
        )

    stored = sorted(r["text"] for r in index.query("oldalpha oldbeta newalpha newbeta"))
    assert stored == ["oldalpha guide", "oldbeta guide"]


def test_matching_batch_still_returns_every_id():
    index = KeywordIndex()

    ids = index.add_documents(TEXTS, ids=["a", "b"], metadatas=[{}, {}])

    assert ids == ["a", "b"]
    assert index.stats().document_count == 2
