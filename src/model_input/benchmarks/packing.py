"""Packing measurements: padding, time and peak memory of streaming packing on toy documents.

Run: uv run python -m model_input.benchmarks.packing --padding  -> results/toy_padding.json
     uv run python -m model_input.benchmarks.packing --boundaries  -> results/toy_boundaries.json
     uv run python -m model_input.benchmarks.packing  -> results/toy_stream.json
     uv run python -m model_input.benchmarks.packing --index  -> results/toy_room_index.json
     uv run python -m model_input.benchmarks.packing --strategies  -> results/toy_strategies.json
     uv run python -m model_input.benchmarks.packing --placement  -> results/toy_placement.json
Times are end to end (split, place, build rows; rows dropped at once), median of 3 runs.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from model_input import packing as pk
from model_input import toy
from model_input.benchmarks.machine import power_policy
from model_input.targets import IGNORE, pad_batch, padding_report

SEQ_LEN = 64
OUT = Path("results/toy_stream.json")
OUT_INDEX = Path("results/toy_room_index.json")
OUT_STRATEGIES = Path("results/toy_strategies.json")
Packer = Callable[[Iterable[list[int]]], Iterable[pk.PackedRow]]


def lazy_docs(lengths: list[int]) -> Iterator[list[int]]:
    """Create each document only when it is asked for, as a reader of a large file would."""
    for d, n in enumerate(lengths, start=1):
        yield [d * 100 + i for i in range(1, n)] + [toy.EOS]


def whole_corpus(place: pk.Placer) -> Packer:
    """Next-fit and best-fit decreasing: load every document, then place them all."""

    def pack(docs: Iterable[list[int]]) -> Iterable[pk.PackedRow]:
        pieces = pk.split_long(list(docs), SEQ_LEN)
        placement = place([len(p) for p in pieces], SEQ_LEN)
        return pk.rows_from_placement(pieces, placement, SEQ_LEN, toy.EOS)

    return pack


def streaming(buffer_size: int, place: pk.Placer = pk.best_fit_decreasing) -> Packer:
    """Streaming with a given buffer; the full scan unless another placement is given."""
    return lambda docs: pk.pack_stream(docs, SEQ_LEN, toy.EOS, buffer_size, place)


def measure(
    pack: Packer, lengths: list[int], runs: int = 3, trace: bool = True
) -> dict[str, float | int]:
    """Measure padding share, median time and peak Python memory (traced in a separate run).

    Tracing slows the full scan of best-fit decreasing many times over: switch it off there for
    large corpora. next_fit holds the same pieces and rows, so its peak stands in for it.
    """
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        n_rows = n_pad = 0
        for row in pack(lazy_docs(lengths)):
            n_rows += 1
            n_pad += row.seg_ids.count(pk.PAD_SEG)
        times.append((time.perf_counter() - start) * 1000)
    result: dict[str, float | int] = {
        "rows": n_rows,
        "padding_share": round(n_pad / (n_rows * SEQ_LEN), 4),
        "ms": round(statistics.median(times), 1),
    }
    if trace:
        tracemalloc.start()
        for _row in pack(lazy_docs(lengths)):
            pass
        result["peak_mb"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 2)
        tracemalloc.stop()
    return result


def main() -> None:
    """Sweep the buffer size at 10k documents, then the corpus size at a fixed buffer."""
    lengths = [len(d.ids) for d in toy.toy_corpus(40_000, seed=0)]
    packers: dict[str, Packer] = {
        "next_fit": whole_corpus(pk.next_fit),
        "bfd_whole": whole_corpus(pk.best_fit_decreasing),
        **{f"stream_{b}": streaming(b) for b in (10, 100, 1000, 5000)},
    }
    by_buffer = {name: measure(p, lengths[:10_000]) for name, p in packers.items()}
    scaling = {
        n: {
            "next_fit": measure(packers["next_fit"], lengths[:n]),
            "bfd_whole": measure(packers["bfd_whole"], lengths[:n], trace=False),
            "stream_1000": measure(packers["stream_1000"], lengths[:n]),
        }
        for n in (10_000, 20_000, 40_000)
    }
    for name, r in by_buffer.items():
        padding = f"{r['padding_share']:7.2%}"
        print(f"{name:12} padding {padding}  {r['ms']:8.1f} ms  {r['peak_mb']:6.2f} MB")
    for n, by_name in scaling.items():
        print(n, {k: (v["ms"], v.get("peak_mb")) for k, v in by_name.items()})
    OUT.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy lengths (seed 0), documents created lazily",
                "seq_len": SEQ_LEN,
                "power_policy": power_policy(),
                "docs_10000": by_buffer,
                "scaling": scaling,
            },
            indent=1,
        )
        + "\n"
    )


def place_ms(place: pk.Placer, lengths: list[int], runs: int) -> float:
    """Median time of the placement alone, in ms."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        place(lengths, SEQ_LEN)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 1)


def main_index() -> None:
    """Room index: full scan against room index, placement alone and inside the stream."""
    lengths = [len(d.ids) for d in toy.toy_corpus(40_000, seed=0)]
    placement = {}
    for n in (10_000, 20_000, 40_000):
        pieces = [len(p) for p in pk.split_long(list(lazy_docs(lengths[:n])), SEQ_LEN)]
        scan, index = pk.best_fit_decreasing, pk.best_fit_decreasing_indexed
        placement[n] = {
            "scan_ms": place_ms(scan, pieces, runs=3),
            "index_ms": place_ms(index, pieces, runs=5),
            "same_rows": scan(pieces, SEQ_LEN) == index(pieces, SEQ_LEN),
        }
        print(n, placement[n])
    stream = {}
    for b in (1000, 5000, 10_000):
        stream[b] = {
            "scan": measure(streaming(b), lengths, trace=False),
            "index": measure(streaming(b, pk.best_fit_decreasing_indexed), lengths),
        }
        print(b, stream[b])
    OUT_INDEX.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy lengths (seed 0); stream = 40k documents, end to end",
                "seq_len": SEQ_LEN,
                "power_policy": power_policy(),
                "placement_only": placement,
                "stream_40000_by_buffer": stream,
            },
            indent=1,
        )
        + "\n"
    )


def main_strategies() -> None:
    """Every strategy on the same 10k documents, same metrics, boundaries applied.

    trained_share = slots whose label is a real target; targets_kept = trained targets out of
    the next-token pairs the documents offer.
    """
    docs = list(lazy_docs([len(d.ids) for d in toy.toy_corpus(10_000, seed=0)]))
    available = sum(len(ids) - 1 for ids in docs)
    table: dict[str, dict[str, float | int]] = {}

    def add(name: str, n_rows: int, n_pad: int, trained: int) -> None:
        slots = n_rows * SEQ_LEN
        table[name] = {
            "rows": n_rows,
            "padding_share": round(n_pad / slots, 4),
            "trained_share": round(trained / slots, 4),
            "targets_kept": round(trained / available, 4),
        }
        print(name, table[name])

    padded = pad_batch(docs, SEQ_LEN, toy.EOS)
    add(
        "one_doc_per_row",
        len(padded),
        sum(r.attention_mask.count(0) for r in padded),
        sum(SEQ_LEN - r.labels.count(IGNORE) for r in padded),
    )
    packers: dict[str, Packer] = {
        "concat_chunk": lambda d: pk.concat_chunk(list(d), SEQ_LEN),
        "next_fit": whole_corpus(pk.next_fit),
        "bfd_whole": whole_corpus(pk.best_fit_decreasing_indexed),
        "stream_1000": streaming(1000, pk.best_fit_decreasing_indexed),
    }
    for name, pack in packers.items():
        rows = list(pack(docs))
        add(
            name,
            len(rows),
            sum(r.seg_ids.count(pk.PAD_SEG) for r in rows),
            sum(
                SEQ_LEN - pk.boundary_labels(r.labels, r.seg_ids, r.label_seg_ids).count(IGNORE)
                for r in rows
            ),
        )
    OUT_STRATEGIES.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy_corpus(10000, seed=0), boundaries applied to every packed row",
                "seq_len": SEQ_LEN,
                "strategies": table,
            },
            indent=1,
        )
        + "\n"
    )


OUT_PADDING = Path("results/toy_padding.json")
OUT_BOUNDARIES = Path("results/toy_boundaries.json")
SEQ_LENS = (16, 32, 64, 98)


def main_padding() -> None:
    """One document per row, padded: padding, truncated documents and lost targets per seq_len."""
    docs = [d.ids for d in toy.toy_corpus(10_000, seed=0)]
    reports = [padding_report(docs, n, toy.EOS) for n in SEQ_LENS]
    OUT_PADDING.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy_corpus(10000, seed=0), pad_id = EOS = 0",
                "reports": reports,
            },
            indent=1,
        )
        + "\n"
    )
    for r in reports:
        print(r)


def main_boundaries() -> None:
    """Concat + chunk with a plain causal mask, then with positions, boundary labels, cu_seqlens."""
    docs = [d.ids for d in toy.toy_corpus(10_000, seed=0)]
    before = {n: pk.leak_report(pk.concat_chunk(docs, n)) for n in SEQ_LENS}
    after = {n: pk.boundary_report(pk.concat_chunk(docs, n)) for n in SEQ_LENS}
    OUT_BOUNDARIES.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy_corpus(10000, seed=0); concat + chunk; before = plain causal mask, "
                "after = position reset + boundary labels + block-diagonal mask",
                "before": before,
                "after": after,
            },
            indent=1,
        )
        + "\n"
    )
    for n in SEQ_LENS:
        print(n, before[n], after[n])


OUT_PLACEMENT = Path("results/toy_placement.json")


def placement_ms(place: pk.Placer, lengths: list[int], seq_len: int) -> float:
    """Placement alone: one warm-up, then the median of 3 runs, in ms."""
    place(lengths, seq_len)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        place(lengths, seq_len)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 2)


def docs_per_row(placement: list[list[int]], first: bool) -> float:
    """Mean documents per row over the first or last 10 % of rows (in creation order)."""
    k = max(1, len(placement) // 10)
    part = placement[:k] if first else placement[-k:]
    return round(sum(len(r) for r in part) / k, 2)


def main_placement() -> None:
    """Whole pieces per row: next-fit and best-fit decreasing per seq_len, then their scaling."""
    docs = [d.ids for d in toy.toy_corpus(10_000, seed=0)]
    out: dict[str, dict[int, dict[str, float | int]]] = {"next_fit": {}, "best_fit_decreasing": {}}
    for n in SEQ_LENS:
        pieces = pk.split_long(docs, n)
        lengths = [len(p) for p in pieces]
        for name, place in (
            ("next_fit", pk.next_fit),
            ("best_fit_decreasing", pk.best_fit_decreasing),
        ):
            placement = place(lengths, n)
            rows = pk.rows_from_placement(pieces, placement, n, toy.EOS)
            report: dict[str, float | int] = {
                "docs_longer_than_row": sum(len(d) > n for d in docs),
                "pieces": len(pieces),
                **pk.placement_report(lengths, placement, n),
                **pk.boundary_report(rows),
                "ms": placement_ms(place, lengths, n),
            }
            if name == "best_fit_decreasing":
                report["docs_per_row_first_10pct"] = docs_per_row(placement, first=True)
                report["docs_per_row_last_10pct"] = docs_per_row(placement, first=False)
            out[name][n] = report
            print(name, n, report)
    scaling: dict[int, dict[str, float]] = {}
    for count in (5_000, 10_000, 20_000, 40_000):
        lengths = [
            len(p) for p in pk.split_long([d.ids for d in toy.toy_corpus(count, seed=0)], SEQ_LEN)
        ]
        scaling[count] = {
            "next_fit": placement_ms(pk.next_fit, lengths, SEQ_LEN),
            "best_fit_decreasing": placement_ms(pk.best_fit_decreasing, lengths, SEQ_LEN),
        }
        print(count, scaling[count])
    OUT_PLACEMENT.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy_corpus(10000, seed=0); split_long, then placement of whole pieces",
                **out,
                "scaling_seq64_ms": scaling,
                "timing": "pure Python, 1 warm-up + median of 3; placement only",
                "power_policy": power_policy(),
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    if "--padding" in sys.argv[1:]:
        main_padding()
    elif "--boundaries" in sys.argv[1:]:
        main_boundaries()
    elif "--index" in sys.argv[1:]:
        main_index()
    elif "--strategies" in sys.argv[1:]:
        main_strategies()
    elif "--placement" in sys.argv[1:]:
        main_placement()
    else:
        main()
