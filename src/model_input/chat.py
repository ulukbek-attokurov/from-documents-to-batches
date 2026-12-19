"""Chat data for supervised fine-tuning (SFT): toy chats, rendering, and loss masks.

Toy chat tokens describe themselves, like the toy corpus: in chat c, turn t (1-based), the i-th
content token is c*1000 + t*100 + i, so a test reads the chat and turn of any token at a glance.
Ids below 100 are reserved for special tokens (used by the chat template).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from model_input.targets import IGNORE, next_token_pairs

SYSTEM, USER, ASSISTANT = "system", "user", "assistant"

# Toy shape (*estimate*, not measured): user turns median ~8 tokens, answers median ~12, a system
# prompt in half of the chats, 1-3 user/assistant exchanges. Real chat shapes are not measured here.
_MEDIAN = {SYSTEM: 5.0, USER: 8.0, ASSISTANT: 12.0}
_SIGMA = 0.6
MAX_TURN_LEN = 99
Masker = Callable[[list[int]], tuple[list[int], list[int]]]  # ids -> (inputs, labels)


@dataclass(frozen=True)
class Turn:
    """One message of a chat: who speaks and the content token ids (no special tokens)."""

    role: str
    ids: list[int]


@dataclass(frozen=True)
class ToyChat:
    """A toy chat: its number and its turns, in order."""

    chat_id: int
    turns: list[Turn]


def toy_chats(n_chats: int, seed: int = 0) -> list[ToyChat]:
    """Return n_chats toy chats: optional system turn, then 1-3 user/assistant exchanges."""
    rng = np.random.default_rng(seed)
    chats = []
    for c in range(1, n_chats + 1):
        roles = [SYSTEM] if rng.random() < 0.5 else []
        roles += [USER, ASSISTANT] * int(rng.integers(1, 4))
        turns = []
        for t, role in enumerate(roles, start=1):
            length = rng.lognormal(math.log(_MEDIAN[role]), _SIGMA)
            n = int(np.clip(np.rint(length), 1, MAX_TURN_LEN))
            turns.append(Turn(role, [c * 1000 + t * 100 + i for i in range(1, n + 1)]))
        chats.append(ToyChat(c, turns))
    return chats


def turn_of(token: int) -> tuple[int, int]:
    """Return (chat, turn) of a toy content token."""
    return token // 1000, token % 1000 // 100


# -------------------------------------------------------------------------------------------------
# plain concatenation, as if the chat were one document.


def concat_chat(chat: ToyChat) -> tuple[list[int], list[str]]:
    """Join all turns into one token list; also return each token's role (for measuring only)."""
    ids: list[int] = []
    roles: list[str] = []
    for turn in chat.turns:
        ids += turn.ids
        roles += [turn.role] * len(turn.ids)
    return ids, roles


def target_roles(chats: list[ToyChat]) -> dict[str, int]:
    """Plain concat + next-token pairs: count training targets by the role of the target token."""
    counts = {SYSTEM: 0, USER: 0, ASSISTANT: 0}
    for chat in chats:
        ids, roles = concat_chat(chat)
        _, labels = next_token_pairs(ids)
        # label i is token i+1, so its role is roles[i+1]
        for lab, role in zip(labels, roles[1:], strict=True):
            if lab != IGNORE:
                counts[role] += 1
    return counts


# -------------------------------------------------------------------------------------------------
# a chat template (ChatML, as Qwen2.5 uses), on toy ids.
#   <|im_start|>role\n content <|im_end|>\n     for every turn
# At inference the prompt ends with "<|im_start|>assistant\n" (add_generation_prompt), so the model
# must produce only the answer content and its <|im_end|>, the token that tells the server to stop.

IM_START, IM_END, NL = 1, 2, 3
ROLE_ID = {SYSTEM: 4, USER: 5, ASSISTANT: 6}
SPECIAL_NAME = {IM_START: "<s>", IM_END: "</s>", NL: r"\n", 4: "system", 5: "user", 6: "assistant"}
RESPONSE_TEMPLATE = [IM_START, ROLE_ID[ASSISTANT], NL]  # what starts every answer
ANSWER, TEMPLATE = "answer", "template"  # parts of an assistant turn: generated vs given


def render(chat: ToyChat) -> tuple[list[int], list[str]]:
    r"""Render a chat with the ChatML template; also return each token's part (for measuring only).

    Parts: "system" / "user" for every token of those turns (specials included); for an assistant
    turn, "template" for the header <s> assistant \\n and the closing \\n, "answer" for the content
    and its </s>. "answer" tokens are exactly the ones the model must learn to generate.
    """
    ids: list[int] = []
    parts: list[str] = []
    for turn in chat.turns:
        ids += [IM_START, ROLE_ID[turn.role], NL, *turn.ids, IM_END, NL]
        if turn.role == ASSISTANT:
            parts += [TEMPLATE] * 3 + [ANSWER] * (len(turn.ids) + 1) + [TEMPLATE]
        else:
            parts += [turn.role] * (len(turn.ids) + 5)
    return ids, parts


def show(ids: list[int]) -> str:
    """Readable form of toy ids: special tokens by name, content tokens as numbers."""
    return " ".join(SPECIAL_NAME.get(x, str(x)) for x in ids)


def target_parts(chats: list[ToyChat]) -> dict[str, int]:
    """Template + plain next-token pairs (no mask yet): count training targets by part."""
    counts = {SYSTEM: 0, USER: 0, TEMPLATE: 0, ANSWER: 0}
    for chat in chats:
        ids, parts = render(chat)
        _, labels = next_token_pairs(ids)
        for lab, part in zip(labels, parts[1:], strict=True):
            if lab != IGNORE:
                counts[part] += 1
    return counts


# -------------------------------------------------------------------------------------------------
# -100 on the prompt (completion-only loss with one response template, as TRL's old
# DataCollatorForCompletionOnlyLM did): find the first "<s> assistant \n", train only after it.


def find(ids: list[int], pattern: list[int], start: int = 0) -> int:
    """Index of the first occurrence of pattern in ids at or after start, or -1."""
    n = len(pattern)
    for i in range(start, len(ids) - n + 1):
        if ids[i : i + n] == pattern:
            return i
    return -1


def mask_prompt(ids: list[int]) -> tuple[list[int], list[int]]:
    """Next-token pairs whose labels are IGNORE for every target before the first answer token.

    The first answer token is the one right after the first RESPONSE_TEMPLATE. Targets from there
    to the end are kept. No RESPONSE_TEMPLATE in ids -> every label is IGNORE.
    """
    a = find(ids, RESPONSE_TEMPLATE)
    inputs, labels = next_token_pairs(ids)
    if a == -1:
        return inputs, [IGNORE] * len(labels)
    first = a + len(RESPONSE_TEMPLATE)
    return inputs, [IGNORE] * (first - 1) + labels[first - 1 :]


# -------------------------------------------------------------------------------------------------
# multi-turn masks: one trained span per answer, from its first token to its </s>.


def mask_answers(ids: list[int]) -> tuple[list[int], list[int]]:
    """Next-token pairs that keep only targets inside answers: content and closing </s>.

    Every RESPONSE_TEMPLATE opens an answer; it ends at the next IM_END (included). An answer
    cut off before its IM_END (a truncated row) is trained to the end of ids.
    """
    inputs, labels = next_token_pairs(ids)
    out = [IGNORE] * len(labels)
    a = find(ids, RESPONSE_TEMPLATE, 0)
    while a != -1:
        first = a + len(RESPONSE_TEMPLATE)
        end = find(ids, [IM_END], first)
        if end == -1:
            end = len(ids) - 1
        out[first - 1 : end] = labels[first - 1 : end]
        a = find(ids, RESPONSE_TEMPLATE, end)

    return inputs, out


def trained_parts(chats: list[ToyChat], masker: Masker) -> dict[str, int]:
    """Count the targets a masker keeps (label != IGNORE), by part."""
    counts = {SYSTEM: 0, USER: 0, TEMPLATE: 0, ANSWER: 0}
    for chat in chats:
        ids, parts = render(chat)
        _, labels = masker(ids)
        for lab, part in zip(labels, parts[1:], strict=True):
            if lab != IGNORE:
                counts[part] += 1
    return counts


# -------------------------------------------------------------------------------------------------
# real text, real tokenizer (Qwen2.5). The join-tokenization trap: BPE merges across the
# prompt/answer seam, so tokenize(prompt) is not always a prefix of tokenize(prompt + answer), and
# "mask the first len(tokenize(prompt)) tokens" can cut in the wrong place. Fix: tokenize the full
# text once, keep the character span of each answer, and map spans to tokens via offsets.

Span = tuple[int, int]  # [start, end) character positions in the rendered text

# Hand-written sample chats (question, answer) for the tokenizer examples; not a dataset.
TEXT_CHATS = [
    ("What is a cat?", "A cat is a small animal."),
    ("Name two colors.", "Red and blue."),
    ("2+2?", "4"),
    ("Say hi", "hi there!"),
    ("Translate 'dog' to French.", "« chien »"),
    ("Write code that prints 1.", "```python\nprint(1)\n```"),
    ("Capital of Japan?", "Tokyo."),
    ("Is 7 prime?", "Yes, 7 is prime."),
    ("Spell 'data'.", "d-a-t-a"),
    ("Give a year.", "1969"),
    ("Reply with an emoji.", "🙂"),
    ("What does SFT mean?", "Supervised fine-tuning."),
]
PLAIN_PROMPT = "Question: {q}\nAnswer: "  # a plain template whose prompt ends in a space
EOT = "<|endoftext|>"


def render_plain(q: str, a: str) -> tuple[str, str, Span]:
    """Return (prompt, full text, answer span); the answer span covers the answer and EOT."""
    prompt = PLAIN_PROMPT.format(q=q)
    full = prompt + a + EOT
    return prompt, full, (len(prompt), len(full))


def mask_by_prompt_length(prompt_ids: list[int], ids: list[int]) -> tuple[list[int], list[int]]:
    """Mask naively: assume the first len(prompt_ids) tokens of ids are the prompt."""
    inputs, labels = next_token_pairs(ids)
    n = len(prompt_ids)
    return inputs, [IGNORE] * (n - 1) + labels[n - 1 :]


def mask_from_offsets(
    ids: list[int], offsets: list[Span], spans: list[Span]
) -> tuple[list[int], list[int]]:
    """Next-token pairs that keep a target if its token overlaps any answer span.

    offsets[t] = (start, end) characters of token t in the text; spans = answer character spans.
    A token overlaps a span (s, e) if start < e and end > s: a token that begins in the prompt
    but carries answer characters (" A" after "Answer:") must be generated, so it is trained.
    """
    inputs, labels = next_token_pairs(ids)
    keep = [any(start < e and end > s for s, e in spans) for start, end in offsets]
    return inputs, [lab if keep[i + 1] else IGNORE for i, lab in enumerate(labels)]


# -------------------------------------------------------------------------------------------------
# masks from the template itself. HF apply_chat_template(..., return_assistant_tokens_mask
# =True) marks the tokens a template wraps in {% generation %} ... {% endgeneration %}; it uses the
# same overlap rule as `mask_from_offsets` on the rendered text's offsets. Qwen2.5's template
# has no such tags, so the mask comes back all zeros (with only a log warning): tag a copy.

Message = dict[str, str]

_QWEN_TURN = "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
_QWEN_TURN_TAGGED = (
    "{%- if message.role == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- generation %}{{- message.content + '<|im_end|>' }}{%- endgeneration %}"
    "{{- '\\n' }}"
    "{%- else %}" + _QWEN_TURN + "{%- endif %}"
)
QWEN_DEFAULT_SYSTEM = "You are a helpful assistant."  # added by the template when none is given


def with_generation_tags(template: str) -> str:
    """Qwen2.5 template with the answer (content + <|im_end|>) of plain assistant turns tagged."""
    if _QWEN_TURN not in template:
        raise ValueError("not the Qwen2.5 ChatML template this patch expects")
    return template.replace(_QWEN_TURN, _QWEN_TURN_TAGGED)


def render_chatml(messages: list[Message]) -> tuple[str, list[Span]]:
    """Our own ChatML rendering (as Qwen2.5) with the character span of every answer."""
    if not messages or messages[0]["role"] != SYSTEM:
        messages = [{"role": SYSTEM, "content": QWEN_DEFAULT_SYSTEM}, *messages]
    text, spans = "", []
    for m in messages:
        text += f"<|im_start|>{m['role']}\n"
        if m["role"] == ASSISTANT:
            start = len(text)
            text += m["content"] + "<|im_end|>"
            spans.append((start, len(text)))
            text += "\n"
        else:
            text += m["content"] + "<|im_end|>\n"
    return text, spans


def labels_from_token_mask(ids: list[int], mask: list[int]) -> tuple[list[int], list[int]]:
    """HF-style token mask (1 = train this token) -> our shifted (inputs, labels)."""
    inputs, labels = next_token_pairs(ids)
    return inputs, [lab if mask[i + 1] else IGNORE for i, lab in enumerate(labels)]


def text_conversations() -> list[list[Message]]:
    """Two-exchange chats built from TEXT_CHATS, every second one with a system prompt."""
    convs = []
    for k in range(len(TEXT_CHATS) - 1):
        (q1, a1), (q2, a2) = TEXT_CHATS[k], TEXT_CHATS[k + 1]
        conv = [{"role": USER, "content": q1}, {"role": ASSISTANT, "content": a1}]
        conv += [{"role": USER, "content": q2}, {"role": ASSISTANT, "content": a2}]
        if k % 2:
            conv = [{"role": SYSTEM, "content": "Answer briefly."}, *conv]
        convs.append(conv)
    return convs
