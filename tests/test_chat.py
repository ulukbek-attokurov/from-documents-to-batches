"""Chat formatting and loss masks."""

import pytest

from model_input import chat as ch
from model_input.targets import IGNORE


def test_toy_chats_describe_themselves() -> None:
    chats = ch.toy_chats(200, seed=0)
    assert ch.toy_chats(200, seed=0) == chats  # reproducible
    for c in chats:
        roles = [t.role for t in c.turns]
        body = roles[1:] if roles[0] == ch.SYSTEM else roles
        pairs = len(body) // 2
        assert body[0::2] == [ch.USER] * pairs and body[1::2] == [ch.ASSISTANT] * pairs
        for t_no, turn in enumerate(c.turns, start=1):
            assert {ch.turn_of(x) for x in turn.ids} == {(c.chat_id, t_no)}


def test_plain_concat_trains_on_every_role() -> None:
    user, answer = ch.Turn(ch.USER, [1101, 1102]), ch.Turn(ch.ASSISTANT, [1201, 1202, 1203])
    chat = ch.ToyChat(1, [user, answer])
    ids, _ = ch.concat_chat(chat)
    assert ids == [1101, 1102, 1201, 1202, 1203]
    assert ch.target_roles([chat]) == {ch.SYSTEM: 0, ch.USER: 1, ch.ASSISTANT: 3}
    counts = ch.target_roles(ch.toy_chats(1000, seed=0))
    assert (
        counts[ch.USER] > 0 and counts[ch.SYSTEM] > 0
    )  # the problem the template and the masks fix


def test_template_marks_roles_and_ends() -> None:
    user, answer = ch.Turn(ch.USER, [1101, 1102]), ch.Turn(ch.ASSISTANT, [1201, 1202, 1203])
    ids, parts = ch.render(ch.ToyChat(1, [user, answer]))
    assert ch.show(ids) == r"<s> user \n 1101 1102 </s> \n <s> assistant \n 1201 1202 1203 </s> \n"
    assert parts == ["user"] * 7 + ["template"] * 3 + ["answer"] * 4 + ["template"]
    # every turn costs 5 template tokens; the answer part = content + its </s>
    chats = ch.toy_chats(1000, seed=0)
    for c in chats[:50]:
        ids, parts = ch.render(c)
        assert len(ids) == len(parts) == sum(len(t.ids) + 5 for t in c.turns)
        n_answers = sum(t.role == ch.ASSISTANT for t in c.turns)
        ends = [i for i, x in enumerate(ids) if x == ch.IM_END and parts[i] == ch.ANSWER]
        assert len(ends) == n_answers
    counts = ch.target_parts(chats)
    # without a mask, most targets are not answers
    assert counts[ch.ANSWER] < sum(counts.values()) / 2


def _one_exchange() -> list[int]:
    user, answer = ch.Turn(ch.USER, [1101, 1102]), ch.Turn(ch.ASSISTANT, [1201, 1202, 1203])
    return ch.render(ch.ToyChat(1, [user, answer]))[0]


def test_find_pattern() -> None:
    ids = _one_exchange()
    assert ch.find(ids, ch.RESPONSE_TEMPLATE) == 7
    assert ch.find(ids, ch.RESPONSE_TEMPLATE, start=8) == -1
    assert ch.find(ids, [ch.IM_END, ch.NL]) == 5


def test_mask_prompt_single_turn() -> None:
    ids = _one_exchange()
    inputs, labels = ch.mask_prompt(ids)
    assert inputs == ids[:-1]  # the model still sees the whole prompt
    #            <s> user \n 1101 1102 </s> \n <s> asst | targets 1201 1202 1203 </s> \n
    assert labels == [IGNORE] * 9 + [1201, 1202, 1203, ch.IM_END, ch.NL]


def test_mask_prompt_edge_cases() -> None:
    no_answer = ch.render(ch.ToyChat(1, [ch.Turn(ch.USER, [1101])]))[0]
    assert ch.mask_prompt(no_answer) == (no_answer[:-1], [IGNORE] * (len(no_answer) - 1))
    sys_turn = ch.Turn(ch.SYSTEM, [1101])
    user, answer = ch.Turn(ch.USER, [1201]), ch.Turn(ch.ASSISTANT, [1301])
    ids = ch.render(ch.ToyChat(1, [sys_turn, user, answer]))[0]
    # system 1 + 5 template, user 1 + 5, header 3 -> first answer token at 15, 14 labels masked
    assert ch.mask_prompt(ids)[1] == [IGNORE] * 14 + [1301, ch.IM_END, ch.NL]


def _two_exchanges() -> list[int]:
    turns = [
        ch.Turn(ch.USER, [1101]),
        ch.Turn(ch.ASSISTANT, [1201, 1202]),
        ch.Turn(ch.USER, [1301]),
        ch.Turn(ch.ASSISTANT, [1401]),
    ]
    return ch.render(ch.ToyChat(1, turns))[0]


def test_mask_answers_by_hand() -> None:
    ids = _two_exchanges()
    inputs, labels = ch.mask_answers(ids)
    assert inputs == ids[:-1]
    x = IGNORE
    #   answer 1 = targets 9-11, answer 2 = targets 22-23 -> labels 8-10 and 21-22
    assert labels == [x] * 8 + [1201, 1202, ch.IM_END] + [x] * 10 + [1401, ch.IM_END] + [x]
    assert ch.mask_answers(ids[:11])[1] == [x] * 8 + [1201, 1202]  # row cut inside answer 1
    no_answer = ch.render(ch.ToyChat(1, [ch.Turn(ch.USER, [1101])]))[0]
    assert ch.mask_answers(no_answer) == (no_answer[:-1], [x] * (len(no_answer) - 1))


def test_trains_every_answer_and_nothing_else() -> None:
    chats = ch.toy_chats(1000, seed=0)
    kept = ch.trained_parts(chats, ch.mask_answers)
    assert kept[ch.SYSTEM] == kept[ch.USER] == kept[ch.TEMPLATE] == 0
    assert kept[ch.ANSWER] == ch.target_parts(chats)[ch.ANSWER]


def test_mask_from_offsets_by_hand() -> None:
    #  text: "Answer: A cat"   prompt = "Answer: " (8 chars), answer span (8, 13)
    #  tokens: "Answer"(0,6) ":"(6,7) " A"(7,9) " cat"(9,13)  <- " A" starts in the prompt
    ids, offsets = [10, 11, 12, 13], [(0, 6), (6, 7), (7, 9), (9, 13)]
    assert ch.mask_from_offsets(ids, offsets, [(8, 13)]) == ([10, 11, 12], [IGNORE, 12, 13])
    assert ch.mask_from_offsets(ids, offsets, [(0, 6), (9, 13)])[1] == [IGNORE, IGNORE, 13]
    assert ch.mask_from_offsets(ids, offsets, [])[1] == [IGNORE] * 3
    assert ch.mask_from_offsets(ids, offsets, [(6, 7)])[1] == [11, IGNORE, IGNORE]


def test_offsets_mask_on_qwen_keeps_whole_answer() -> None:
    pytest.importorskip("tokenizers")
    from model_input.tokenize import load_tokenizer

    try:
        tok = load_tokenizer()
    except Exception:
        pytest.skip("Qwen2.5 tokenizer unavailable (offline?)")
    prompt, full, span = ch.render_plain("What is a cat?", "A cat is a small animal.")
    e = tok.encode(full, add_special_tokens=False)
    ids, offsets = list(e.ids), [(s, t) for s, t in e.offsets]
    _, labels = ch.mask_from_offsets(ids, offsets, [span])
    kept = [t for t in labels if t != IGNORE]
    assert tok.decode(kept, skip_special_tokens=False) == " A cat is a small animal." + ch.EOT
    naive = ch.mask_by_prompt_length(list(tok.encode(prompt, add_special_tokens=False).ids), ids)
    assert [t for t in naive[1] if t != IGNORE] != kept  # the trap: the naive mask differs


def test_template_mask_needs_generation_tags_and_matches_offsets() -> None:
    transformers = pytest.importorskip("transformers")
    from model_input.tokenize import MODEL

    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    except OSError:
        pytest.skip("Qwen2.5 tokenizer unavailable (offline?)")
    conv = ch.text_conversations()[1]  # system + two exchanges
    plain = tok.apply_chat_template(conv, return_dict=True, return_assistant_tokens_mask=True)
    assert sum(plain["assistant_masks"]) == 0  # Qwen2.5 has no {% generation %}: silently empty
    tagged = ch.with_generation_tags(tok.chat_template)
    out = tok.apply_chat_template(
        conv, chat_template=tagged, return_dict=True, return_assistant_tokens_mask=True
    )
    ids, mask = list(out["input_ids"]), list(out["assistant_masks"])
    kept = [t for t, m in zip(ids, mask, strict=True) if m]
    assert tok.decode(kept) == "Red and blue.<|im_end|>4<|im_end|>"
    text, spans = ch.render_chatml(conv)
    assert text == tok.apply_chat_template(conv, chat_template=tagged, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ours = ch.mask_from_offsets(list(enc["input_ids"]), list(enc["offset_mapping"]), spans)
    assert ours == ch.labels_from_token_mask(ids, mask)
