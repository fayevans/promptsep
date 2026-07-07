"""Command-line interface for promptsep."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .config import SeparatorConfig, STFTConfig
from .io import read_wav, write_wav
from .lexicon import load_lexicon
from .separator import Separator
from .text.encoder import QueryEncoder


def _default_output(input_path: str, query: str) -> str:
    """Derive an output path next to the input, tagged with a query slug."""
    src = Path(input_path)
    slug = "".join(c if c.isalnum() else "-" for c in query.lower()).strip("-")[:24]
    slug = slug or "separated"
    return str(src.with_name(f"{src.stem}.{slug}{src.suffix or '.wav'}"))


def _cmd_separate(args: argparse.Namespace) -> int:
    signal, sample_rate = read_wav(args.input)
    output = args.output or _default_output(args.input, args.query)
    config = SeparatorConfig(
        stft=STFTConfig(sample_rate=sample_rate),
        method=args.method,
        mask_floor=args.floor,
        mask_power=args.mask_power,
    )
    estimate = Separator(config).separate(signal, args.query, sample_rate=sample_rate)
    write_wav(output, estimate, sample_rate=sample_rate)
    print(f"wrote {output} ({estimate.size} samples @ {sample_rate} Hz)")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    profile = QueryEncoder().encode(args.query)
    print(f"query:     {args.query!r}")
    print(f"labels:    {', '.join(profile.labels) or '(none — neutral)'}")
    print(f"harmonic:  {profile.harmonic:.2f}")
    print(f"percussive:{profile.percussive:.2f}")
    print(f"noise:     {profile.noise:.2f}")
    print(f"band:      {profile.center_hz:.0f} Hz +/- {profile.width_octaves:.1f} oct")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    lexicon = load_lexicon()
    print(f"promptsep {__version__}")
    print(f"concepts ({len(lexicon.concepts)}): {', '.join(lexicon.concept_names)}")
    print(f"modifiers ({len(lexicon.modifiers)}): {', '.join(sorted(lexicon.modifiers))}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptsep",
        description="Separate a target sound from a mixture using a text query.",
    )
    parser.add_argument("--version", action="version", version=f"promptsep {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    separate = subparsers.add_parser("separate", help="separate a target from a mixture")
    separate.add_argument("input", help="path to the input mixture WAV")
    separate.add_argument("query", help="natural-language description of the target")
    separate.add_argument(
        "-o",
        "--output",
        default=None,
        help="path to write the result WAV (defaults to next to the input)",
    )
    separate.add_argument("--method", choices=["mask", "nmf"], default="mask")
    separate.add_argument("--floor", type=float, default=0.0, help="minimum mask value in [0, 1]")
    separate.add_argument("--mask-power", type=float, default=2.0, help="mask sharpening exponent")
    separate.set_defaults(func=_cmd_separate)

    profile = subparsers.add_parser("profile", help="show the acoustic profile of a query")
    profile.add_argument("query", help="natural-language description of the target")
    profile.set_defaults(func=_cmd_profile)

    info = subparsers.add_parser("info", help="list known concepts and modifiers")
    info.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    result: int = func(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
