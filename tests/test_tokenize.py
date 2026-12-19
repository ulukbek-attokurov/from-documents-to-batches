"""Tokenization with the Qwen2.5 tokenizer (downloaded from the Hugging Face Hub)."""

import pytest

from model_input import tokenize


@pytest.fixture(scope="module")
def tok():  # type: ignore[no-untyped-def]
    try:
        return tokenize.load_tokenizer()
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")


def test_encode_documents_appends_one_eos(tok) -> None:  # type: ignore[no-untyped-def]
    eos = tok.token_to_id(tokenize.EOS)
    ids = tokenize.encode_documents(tok, ["Hello world.", "A second document."])
    assert len(ids) == 2 and all(x[-1] == eos and eos not in x[:-1] for x in ids)
    assert tok.decode(ids[0][:-1]) == "Hello world."


def test_padding_waste() -> None:
    w = tokenize.padding_waste([1, 3, 8], seq_len=4)
    assert w["padding_share"] == round(1 - (1 + 3 + 4) / 12, 4)
    assert w["truncated_docs_share"] == round(1 / 3, 4)
    assert w["tokens_lost_to_truncation_share"] == round(1 - 8 / 12, 4)


def test_batched_equals_one_by_one_across_batch_edges(tok) -> None:  # type: ignore[no-untyped-def]
    from model_input import toy

    texts = toy.TOY_TEXTS * 3  # 12 texts, batch_size 5: batches of 5, 5, 2
    eos = tok.token_to_id(tokenize.EOS)
    one = [[*tok.encode(t, add_special_tokens=False).ids, eos] for t in texts]
    assert tokenize.encode_documents(tok, texts, batch_size=5) == one


def test_pretokenizer_splits_words_and_single_digits(tok) -> None:  # type: ignore[no-untyped-def]
    words = [w for w, _ in tok.pre_tokenizer.pre_tokenize_str("the cat's 2024 mat!")]
    assert words == ["the", "Ġcat", "'s", "Ġ", "2", "0", "2", "4", "Ġmat", "!"]
