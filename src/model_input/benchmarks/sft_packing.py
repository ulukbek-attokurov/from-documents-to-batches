"""SFT packing measurements on toy chats (1000 chats, seq_len 128).

Run: uv run python -m model_input.benchmarks.sft_packing [level1 ...]  -> results/toy_sft_pack.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from model_input import chat as ch
from model_input import sft_packing as sp
from model_input.targets import IGNORE

N_CHATS = 1000
OUT = Path("results/toy_sft_pack.json")


def level1() -> dict[str, object]:
    """Measure step 1 (see the "level" field of the result)."""
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    rows = [sp.pad_chat(c, sp.SEQ_LEN) for c in chats]
    return {
        "level": "1 one masked chat per row, padded",
        "seq_len": sp.SEQ_LEN,
        "chats_longer_than_row": sum(len(c.inputs) > sp.SEQ_LEN for c in chats),
        **sp.row_report(rows, sp.answer_targets(chats)),
    }


def level2() -> dict[str, object]:
    """Measure step 2 (see the "level" field of the result)."""
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    rows = sp.pack_like_pretraining(chats, sp.SEQ_LEN)
    return {
        "level": "2 pretraining packer (split_long + best-fit decreasing + boundaries)",
        "seq_len": sp.SEQ_LEN,
        **sp.row_report(rows, sp.answer_targets(chats)),
    }


def level3() -> dict[str, object]:
    """Measure step 3 (see the "level" field of the result)."""
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    rows = sp.pack_pairs(chats, sp.SEQ_LEN)
    return {
        "level": "3 pack (input, label) pairs, best-fit decreasing, long chats cut at seq_len",
        "seq_len": sp.SEQ_LEN,
        **sp.row_report(rows, sp.answer_targets(chats)),
    }


def level4() -> dict[str, object]:
    """Measure step 4 (see the "level" field of the result)."""
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    offered = sp.answer_targets(chats)
    out: dict[str, object] = {
        "level": "4 chats longer than a row: truncate / drop / split at exchange boundaries",
        "seq_len": sp.SEQ_LEN,
        "chats_longer_than_row": sum(len(c.inputs) > sp.SEQ_LEN for c in chats),
    }
    for policy in sp.POLICIES:
        rows = sp.pack_pairs(chats, sp.SEQ_LEN, policy=policy)
        long = [c for c in chats if len(c.inputs) > sp.SEQ_LEN]
        out[policy] = {
            **sp.row_report(rows, offered),
            "long_chats": sp.long_chat_report(long, sp.SEQ_LEN, policy),
        }
    return out


def level5() -> dict[str, object]:
    """Measure step 5 (see the "level" field of the result)."""
    from transformers import DataCollatorWithFlattening

    collate = DataCollatorWithFlattening(  # type: ignore[no-untyped-call]
        return_tensors="np", return_flash_attn_kwargs=True
    )
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    pieces = sp.make_pieces(chats, sp.SEQ_LEN, "split")
    by_seg = {p.seg: p for p in pieces}
    rows = sp.pack_pairs(chats, sp.SEQ_LEN, policy="split")
    same = {"input_ids": 0, "labels": 0, "position_ids": 0, "cu_seqlens": 0}
    hf_tokens = our_slots = 0
    for row in rows:
        members = sp.row_pieces(row, by_seg)
        out = collate([sp.hf_feature(p) for p in members])
        batch = {k: out[k][0].tolist() for k in ("input_ids", "labels", "position_ids")}
        hf = sp.hf_as_pairs(batch)
        mi = sp.model_input(row)
        real = sum(s != -1 for s in row.seg_ids)  # our row without its padding
        ours = {
            "input_ids": row.input_ids[:real],
            "labels": row.labels[:real],
            "position_ids": mi.position_ids.tolist()[:real],
        }
        for k in ours:
            same[k] += ours[k] == hf[k]
        hf_cu = out["cu_seq_lens_q"].tolist()
        same["cu_seqlens"] += [c - i for i, c in enumerate(hf_cu)] == mi.cu_seqlens.tolist()[
            : len(hf_cu)
        ]
        hf_tokens += len(batch["input_ids"])
        our_slots += real
    return {
        "level": "5 reference check vs HF DataCollatorWithFlattening (split policy)",
        "rows": len(rows),
        "rows_equal": same,
        "hf_tokens": hf_tokens,
        "our_real_slots": our_slots,
        "hf_extra_tokens_one_per_piece": hf_tokens - our_slots,
        "pieces": len(pieces),
    }


def trl_report(chats: list[sp.MaskedChat], strategy: str) -> dict[str, object]:
    """Pack the chats with TRL (HF label convention), collate each row, measure what is trained.

    Extra columns ride along (TRL packs every list column the same way): answer = token j is an
    answer target (chat mask), chat / pos = where token j came from. Measuring only.
    """
    import logging

    from datasets import Dataset
    from trl.data_utils import pack_dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    logging.getLogger("datasets").setLevel(logging.ERROR)
    ds = Dataset.from_dict(
        {
            "input_ids": [c.ids for c in chats],
            "labels": [[IGNORE, *c.labels] for c in chats],
            "answer": [[0] + [int(lab != IGNORE) for lab in c.labels] for c in chats],
            "chat": [[c.chat_id] * len(c.ids) for c in chats],
            "pos": [list(range(len(c.ids))) for c in chats],
        }
    )
    packed = pack_dataset(ds, sp.SEQ_LEN, strategy)
    collate = DataCollatorForLanguageModeling(pad_token_id=sp.PAD_ID)
    tokens = wrong = sees_other = 0
    kept: set[tuple[int, int]] = set()  # (chat, token position) of trained answer targets
    for k in range(len(packed)):
        ex = packed[k]
        batch = collate(
            [{key: ex[key] for key in ("input_ids", "labels", "seq_lengths") if key in ex}]
        )
        labels = batch["labels"][0].tolist()
        answer, chat, pos = ex["answer"], ex["chat"], ex["pos"]
        n = len(ex["input_ids"])
        tokens += n
        starts = set(batch["cu_seq_lens_q"].tolist()) if "cu_seq_lens_q" in batch else {0}
        seg_start = 0
        for p in range(n - 1):  # the loss shift: position p is trained on labels[p + 1]
            if p in starts:
                seg_start = p
            if labels[p + 1] == IGNORE:
                continue
            if not answer[p + 1]:
                wrong += 1
                continue
            kept.add((chat[p + 1], pos[p + 1]))
            sees_other += chat[seg_start] != chat[p + 1] or chat[p] != chat[p + 1]
    whole = cut = lost = 0
    for c in chats:
        for a, b in sp.answer_spans(c.labels):
            got = sum((c.chat_id, j + 1) in kept for j in range(a, b))  # pair j targets token j + 1
            whole += got == b - a
            cut += 0 < got < b - a
            lost += got == 0
    offered = sp.answer_targets(chats)
    return {
        "rows": len(packed),
        "padding_share_if_padded_to_seq_len": round(1 - tokens / (len(packed) * sp.SEQ_LEN), 4),
        "trained_not_answer": wrong,
        "answer_targets_lost_share": round(1 - len(kept) / offered, 4),
        "answers_whole_cut_lost": [whole, cut, lost],
        "answer_targets_seeing_another_chat": sees_other,
    }


def level6() -> dict[str, object]:
    """Measure step 6 (see the "level" field of the result)."""
    import logging

    from transformers import AutoTokenizer
    from trl.chat_template_utils import get_training_chat_template

    from model_input.tokenize import MODEL

    logging.getLogger("transformers").setLevel(logging.ERROR)
    chats = sp.masked_chats(ch.toy_chats(N_CHATS, seed=0))
    out: dict[str, object] = {
        "level": "6 TRL 1.20.0: pack_dataset strategies + collator; its Qwen2.5 training template",
        "seq_len": sp.SEQ_LEN,
    }
    for strategy in ("bfd", "bfd_split", "wrapped"):
        out[strategy] = trl_report(chats, strategy)
    # TRL's own training template (generation tags) vs our offsets mask on the 11 text chats
    tok: Any = AutoTokenizer.from_pretrained(MODEL)
    template = get_training_chat_template(tok, require_prefix_preservation=False)
    ours_template = ch.with_generation_tags(tok.chat_template)
    convs = ch.text_conversations()
    same_ids = diff_tokens = diff_newline_after_end = answers = 0
    for conv in convs:
        kw: dict[str, Any] = {"return_dict": True, "return_assistant_tokens_mask": True}
        trl = tok.apply_chat_template(conv, chat_template=template, **kw)
        ours = tok.apply_chat_template(conv, chat_template=ours_template, **kw)
        same_ids += trl["input_ids"] == ours["input_ids"]
        answers += sum(m["role"] == ch.ASSISTANT for m in conv)
        ids = list(trl["input_ids"])
        for i, (t, o) in enumerate(
            zip(trl["assistant_masks"], ours["assistant_masks"], strict=True)
        ):
            if t != o:
                diff_tokens += 1
                diff_newline_after_end += (
                    t == 1
                    and tok.decode([ids[i]]) == "\n"
                    and tok.decode([ids[i - 1]]) == "<|im_end|>"
                )
    out["trl_training_template"] = {
        "found_for_qwen2_5": template is not None,
        "same_input_ids": f"{same_ids}/{len(convs)}",
        "answers": answers,
        "mask_tokens_different": diff_tokens,
        "of_which_newline_after_im_end_trained_by_trl": diff_newline_after_end,
    }
    return out


LEVELS = {
    "level1": level1,
    "level2": level2,
    "level3": level3,
    "level4": level4,
    "level5": level5,
    "level6": level6,
}


def main(argv: list[str]) -> None:
    """Run every step, update the results file, print the steps named in argv (all if none)."""
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, fn in LEVELS.items():
        results[name] = fn()
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k in argv or not argv}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
