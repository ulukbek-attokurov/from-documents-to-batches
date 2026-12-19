"""Chat formatting and loss-mask measurements on toy chats and hand-written text chats.

Run: uv run python -m model_input.benchmarks.chat  -> results/toy_chat.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from model_input import chat as ch

N_CHATS = 1000
OUT = Path("results/toy_chat.json")


def level1() -> dict[str, object]:
    """Measure step 1 (see the "level" field of the result)."""
    counts = ch.target_roles(ch.toy_chats(N_CHATS, seed=0))
    total = sum(counts.values())
    return {
        "level": "1 plain concat",
        "chats": N_CHATS,
        "targets": counts,
        "share_not_assistant": round(1 - counts[ch.ASSISTANT] / total, 4),
    }


def level2() -> dict[str, object]:
    """Measure step 2 (see the "level" field of the result)."""
    counts = ch.target_parts(ch.toy_chats(N_CHATS, seed=0))
    total = sum(counts.values())
    return {
        "level": "2 chat template, no mask",
        "chats": N_CHATS,
        "targets": counts,
        "share_not_answer": round(1 - counts[ch.ANSWER] / total, 4),
    }


def level3(masker: ch.Masker = ch.mask_prompt, name: str = "3 prefix mask") -> dict[str, object]:
    """Measure step 3 (see the "level" field of the result)."""
    chats = ch.toy_chats(N_CHATS, seed=0)
    single = [c for c in chats if sum(t.role == ch.ASSISTANT for t in c.turns) == 1]
    multi = [c for c in chats if sum(t.role == ch.ASSISTANT for t in c.turns) > 1]
    out: dict[str, object] = {"level": name}
    for name, group in (("single_turn", single), ("multi_turn", multi)):
        kept = ch.trained_parts(group, masker)
        answers = ch.target_parts(group)[ch.ANSWER]  # every answer target in the group
        out[name] = {
            "chats": len(group),
            "trained": kept,
            "share_trained_not_answer": round(1 - kept[ch.ANSWER] / sum(kept.values()), 4),
            "answers_trained_share": round(kept[ch.ANSWER] / answers, 4),
        }
    return out


def level5() -> dict[str, object]:
    """Measure step 5 (see the "level" field of the result)."""
    from model_input.tokenize import load_tokenizer

    tok = load_tokenizer()

    def enc(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    not_prefix = naive_wrong = 0
    examples = []
    for q, a in ch.TEXT_CHATS:
        prompt, full, span = ch.render_plain(q, a)
        e = tok.encode(full, add_special_tokens=False)
        ids, offsets = list(e.ids), [tuple(o) for o in e.offsets]
        prompt_ids = enc(prompt)
        not_prefix += ids[: len(prompt_ids)] != prompt_ids
        naive = ch.mask_by_prompt_length(prompt_ids, ids)[1]
        right = ch.mask_from_offsets(ids, offsets, [span])[1]  # type: ignore[arg-type]
        if naive != right:
            naive_wrong += 1
            lost = [tok.decode([t]) for t, n in zip(right, naive, strict=True) if t != n]
            examples.append({"answer": a, "naive_mask_differs_on": lost})
    # ChatML on the same chats: special tokens and the newline split the text before BPE runs
    chatml_differs = 0
    for q, a in ch.TEXT_CHATS:
        p = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        chatml_differs += enc(p + a + "<|im_end|>\n") != enc(p) + enc(a + "<|im_end|>\n")
    return {
        "level": "5 join-tokenization trap (Qwen2.5 tokenizer, hand-written sample)",
        "chats": len(ch.TEXT_CHATS),
        "plain_prompt": ch.PLAIN_PROMPT,
        "prompt_not_prefix_of_full": not_prefix,
        "naive_mask_wrong": naive_wrong,
        "examples": examples[:3],
        "chatml_pieces_differ_from_whole": chatml_differs,
    }


def level6() -> dict[str, object]:
    """Measure step 6 (see the "level" field of the result)."""
    import logging

    from transformers import AutoTokenizer

    from model_input.tokenize import MODEL

    # silence the missing-tag warning: its effect is measured below
    logging.getLogger("transformers").setLevel(logging.ERROR)
    tok: Any = AutoTokenizer.from_pretrained(MODEL)  # return types vary
    tagged = ch.with_generation_tags(tok.chat_template)
    convs = ch.text_conversations()
    untagged_trained = tagged_trained = agree = same_text = 0
    for conv in convs:
        plain = tok.apply_chat_template(conv, return_dict=True, return_assistant_tokens_mask=True)
        untagged_trained += sum(plain["assistant_masks"])
        out = tok.apply_chat_template(
            conv, chat_template=tagged, return_dict=True, return_assistant_tokens_mask=True
        )
        ids, mask = list(out["input_ids"]), list(out["assistant_masks"])
        tagged_trained += sum(mask)
        text, spans = ch.render_chatml(conv)
        same_text += text == tok.apply_chat_template(conv, chat_template=tagged, tokenize=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ours = ch.mask_from_offsets(list(enc["input_ids"]), list(enc["offset_mapping"]), spans)
        agree += ours == ch.labels_from_token_mask(ids, mask)
    return {
        "level": "6 masks from the template (Qwen2.5, transformers 5.27.0)",
        "conversations": len(convs),
        "qwen_template_has_generation_tags": "{% generation %}" in tok.chat_template,
        "assistant_tokens_untagged_template": untagged_trained,
        "assistant_tokens_tagged_template": tagged_trained,
        "our_render_equals_template_text": same_text,
        "offsets_mask_equals_template_mask": agree,
    }


def main(argv: list[str]) -> None:
    """Run every step, update the results file, print the steps named in argv (all if none)."""
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    results["level1"] = level1()
    results["level2"] = level2()
    results["level3"] = level3()
    results["level4"] = level3(ch.mask_answers, "4 answer spans")
    results["level5"] = level5()
    results["level6"] = level6()
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k in argv or not argv}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
