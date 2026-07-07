"""Show how natural-language queries compile into acoustic profiles.

Run with::

    python examples/inspect_profile.py
"""

from __future__ import annotations

from promptsep import QueryEncoder

QUERIES = [
    "a steady tone",
    "a high whistle",
    "a low rumble",
    "background static hiss",
    "footsteps",
    "birds over noise",
    "a harsh gritty engine",
    "something indescribable",
]


def main() -> None:
    encoder = QueryEncoder()
    header = f"{'query':32s} {'H':>4s} {'P':>4s} {'N':>4s} {'center':>8s} {'width':>6s}  labels"
    print(header)
    print("-" * len(header))
    for query in QUERIES:
        p = encoder.encode(query)
        labels = ", ".join(p.labels) or "(neutral)"
        print(
            f"{query:32s} {p.harmonic:4.1f} {p.percussive:4.1f} {p.noise:4.1f} "
            f"{p.center_hz:8.0f} {p.width_octaves:6.1f}  {labels}"
        )


if __name__ == "__main__":
    main()
