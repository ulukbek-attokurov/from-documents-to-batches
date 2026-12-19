# from-documents-to-batches

How text documents become training batches for a causal language model, built one step at a time
and measured at each step: next-token targets, padding, packing with document boundaries, storage,
shuffling, data loading with exact resume, and chat (SFT) data with loss masks and packing.

Every step starts with the simple method, measures what it wastes or breaks, and fixes that in the
next step. The steps use a small synthetic corpus whose token ids name their document (token
`1203` is token 3 of document 12), so a leak from one document into another is visible by eye.

## What is inside

| Module | What it does |
|---|---|
| `toy`, `byte_tokenizer`, `toy_bpe` | The toy corpus (lengths follow FineWeb-Edu, scaled down 100 times) and two small tokenizers |
| `tokenize` | Batch tokenization with the Qwen2.5 tokenizer, document lengths, padding waste |
| `targets` | Next-token (input, label) pairs, padding, the ignored label `-100` |
| `packing` | Concat + chunk; positions and labels reset at document boundaries, `cu_seqlens`, block-diagonal masks; next-fit, best-fit decreasing (full scan and indexed); streaming packing with a bounded buffer |
| `storage` | A flat `uint32` token file with a row index: read any row without loading the corpus |
| `shuffle` | Global, window and block shuffles, and how mixed their batches are |
| `loader` | PyTorch `Dataset` and collate for packed rows, worker sharding, exact resume after a crash (`torchdata` `StatefulDataLoader`) |
| `chat` | ChatML rendering; loss masks by prompt prefix, by answer spans and by character offsets; the join-tokenization trap |
| `sft_packing` | Packing (input, label) pairs of chats; long chats truncated, dropped or split at exchange boundaries; checks against Hugging Face `DataCollatorWithFlattening` and TRL |
| `benchmarks/` | One script per topic; each writes a JSON file to `results/` |

The explainer [docs/packing-explainer.html](docs/packing-explainer.html) walks through the packing
methods on one example of six documents, with interactive rows and attention masks. Download it and
open it in a browser.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make check                                                     # lint, types, tests
uv run python -m model_input.benchmarks.packing --strategies   # writes results/toy_strategies.json
uv run python -m model_input.benchmarks.sft_packing            # writes results/toy_sft_pack.json
```

The packing run compares five ways to fill rows of 64 tokens with 10,000 toy documents: one document
per row wastes 82.9 % of the slots on padding, best-fit decreasing wastes 0.2 %. The chat benchmarks
and some tests download the Qwen2.5 tokenizer files from the Hugging Face Hub.

## Findings

Labels: **measured** = produced by a script in this repository, file linked; **from docs** = read in
library documentation or source code; **estimate** = computed from assumptions stated next to it.
Measurements use toy data on one laptop (12 cores), except where a finding says otherwise.

**1. Padding wastes most of a row; packing removes the waste but mixes documents.** 10,000 toy
documents, rows of 64 tokens (measured, [`toy_strategies.json`](results/toy_strategies.json)):

| Method | Rows | Padding | Targets kept |
|---|---|---|---|
| One document per row, padded and truncated | 10,000 | 82.9 % | 96.6 % |
| Concat + chunk | 1,930 | 0 % | 99.96 % |
| Next-fit, whole pieces | 2,305 | 16.1 % | 100 % |
| Best-fit decreasing, whole pieces | 1,938 | 0.2 % | 100 % |
| Streaming best-fit decreasing, buffer of 1,000 pieces | 1,941 | 0.4 % | 100 % |

Concat + chunk with a plain causal mask trains 8.1 % of the labels on a token of another document,
and 76.3 % of the tokens attend to another document (83.9 % at 98 tokens). Resetting positions,
ignoring the label at each boundary and using a block-diagonal mask (`cu_seqlens`) bring both to 0
(measured, [`toy_boundaries.json`](results/toy_boundaries.json)). Real text has the same padding
problem: 50,000 FineWeb-Edu documents, Qwen2.5 tokens, one document per row of 2,048 tokens give
60.9 % padding, and truncation drops 23.7 % of the tokens (measured once,
[`fineweb_edu_tokenize.json`](results/fineweb_edu_tokenize.json)).

**2. Best-fit decreasing needs an index; streaming then bounds the memory.** Choosing the row for each
piece by scanning all open rows grows with the square of the corpus: 401.5 ms for 10,000 documents,
6,748 ms for 40,000. A sorted index of free room gives the same rows in 5.9 ms and 32.3 ms (measured,
[`toy_room_index.json`](results/toy_room_index.json)). Packing a stream in buffers of 1,000 pieces keeps
the padding at 0.4 % with a peak of 1.1 MB, whatever the corpus size
([`toy_stream.json`](results/toy_stream.json)). Next-fit against best-fit decreasing for each row
length: [`toy_placement.json`](results/toy_placement.json).

**3. A flat token file reads one row without reading the corpus.** 40,000 documents packed into 7,756
rows: a pickled list of rows takes 7.7 MB and 115.9 ms to read one row; a flat `uint32` file with a
row index takes 2.21 MB and 0.29 ms (measured, [`toy_storage.json`](results/toy_storage.json)).

**4. Shuffling a window is not enough when the sources come in blocks.** The toy corpus has 3 sources
stored one after another, like crawl dumps in shards. With a shuffle window of 1,000 rows, 51 of 242
batches still hold a single source; shuffling blocks of 100 rows first and then a window of 1,000
gives 0 (measured, [`toy_shuffle.json`](results/toy_shuffle.json)). Blocks matter on disk: on the
laptop SSD, 8 KB reads in random order run at 110 MB/s against 2,456 MB/s in file order; blocks of 500
reads reach 1,619 MB/s (measured, [`laptop_random_reads.json`](results/laptop_random_reads.json)).

**5. Resuming must restore the loader state, not replay it.** After a crash at batch 150 the resumed
run matches the uninterrupted run row for row; a restart from zero would repeat 4,800 rows. With 2
workers the first batch after a stateful resume takes 45 ms, against 432 ms when fast-forwarding
(measured, [`toy_resume.json`](results/toy_resume.json)). Worker start method, persistent workers and
prefetch: [`toy_loader_options.json`](results/toy_loader_options.json). Tokens per second a GPU
consumes (estimate: 6 × parameters FLOPs per token at 40 % utilisation) next to what the loader
delivers: [`toy_loader_appetite.json`](results/toy_loader_appetite.json).

**6. Chat data: train on the answers only, and mask by character spans.** 1,000 toy chats (measured,
[`toy_chat.json`](results/toy_chat.json)). With the chat template and no mask, 57.7 % of the targets
are not answer tokens. A mask that hides only the prompt before the first answer still trains 43.0 %
non-answer targets in multi-turn chats; a mask over every answer span trains none. With the Qwen2.5
tokenizer, a mask built from the token count of the prompt alone is wrong on 10 of 12 hand-written
chats, because BPE merges tokens across the prompt/answer seam; a mask from character offsets is
right on all 12. Hugging Face `apply_chat_template(return_assistant_tokens_mask=True)` needs
`{% generation %}` tags in the template (from docs); Qwen2.5's template has none, so the mask is
empty (measured: 0 tokens). With tags added it equals the offsets mask on 11 of 11 chats.

**7. SFT packing: pack (input, label) pairs, not tokens.** 1,000 chats, rows of 128 tokens, 53 chats
longer than a row (measured, [`toy_sft_pack.json`](results/toy_sft_pack.json)):

| Method | Rows | Padding | Non-answer targets trained | Answer targets lost |
|---|---|---|---|---|
| One chat per row, padded | 1,000 | 43.7 % | 0 % | 1.73 % |
| Pretraining packer applied to chats | 586 | 1.7 % | 57.7 % | 0 % |
| Pairs packed, long chats truncated | 574 | 2.0 % | 0 % | 1.73 % |
| Pairs packed, long chats dropped | 521 | 2.2 % | 0 % | 12.2 % |
| Pairs packed, long chats split at exchange boundaries | 581 | 2.3 % | 0 % | 0 % |

Splitting keeps every answer, but 55 answers lose the earlier turns of their chat. Hugging Face
`DataCollatorWithFlattening` builds the same rows on 581 of 581. TRL 1.20.0 (measured, TRL is a dev
dependency used only for this comparison): `bfd` truncates long chats (1.88 % of answer targets lost),
`bfd_split` cuts them at fixed lengths (47 answers cut), and `wrapped` keeps no boundaries, so 55 % of
the answer targets attend to other chats.

## Limitations

- **Toy data.** Every finding except the FineWeb-Edu tokenization numbers uses the synthetic corpus
  and synthetic chats. They show mechanisms and their size on toy shapes, not numbers for a real
  dataset. A run of the full pipeline on FineWeb-Edu is not part of this release.
- The FineWeb-Edu tokenization result is a single run of `tokenize.benchmark` on one shard; the shard
  reader is not in this repository.
- Times come from one laptop (power profile recorded in each file), pure Python, median of 3 runs
  after a warm-up unless the file says otherwise. They compare methods with each other, not machines.
- The loader benchmarks simulate the GPU step (5 ms) and slow rows; they measure the loader, not
  training. The GPU throughput in `toy_loader_appetite.json` is an estimate.
- The join-tokenization and chat-template checks use 12 and 11 hand-written chats.
- No model is trained; the effect of these choices on model quality is not measured here.

## Data and references

- Tokenizer: [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B) (Apache 2.0), downloaded from the
  Hub, not redistributed.
- Length statistics: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  (Lozhkov et al., 2024; ODC-By 1.0). No FineWeb-Edu text is included.
- Related work: Krell et al., 2021, *Efficient Sequence Packing without Cross-contamination*; Ding et
  al., 2024, *Fewer Truncations Improve Language Modeling* (best-fit packing).
- Libraries compared: Transformers 5.27.0, TRL 1.20.0, torchdata 0.11.0.

## How this was made

The code and documentation were written with an AI coding assistant (Claude), which also ran the
benchmarks. The author typed the core functions of the packing and masking steps (next-token pairs,
padding, concat + chunk, boundaries, next-fit, best-fit decreasing, streaming, and the prompt, answer
and offset loss masks) with the assistant's guidance, set the scope, ran the checks of each step and
reviewed the work.

## License

MIT, see [LICENSE](LICENSE). The licence covers the code, not the tokenizer or the dataset.
