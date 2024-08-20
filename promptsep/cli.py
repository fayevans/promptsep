"""Command-line interface for promptsep."""

from __future__ import annotations

import argparse

from . import __version__
from .audio_io import read_wav, write_wav
from .config import SeparatorConfig, STFTConfig
from .separator import Separator


def _cmd_separate(args: argparse.Namespace) -> int:
    signal, sample_rate = read_wav(args.input)
    config = SeparatorConfig(
        stft=STFTConfig(sample_rate=sample_rate),
        method=args.method,
        mask_floor=args.floor,
        mask_power=args.mask_power,
    )
    estimate = Separator(config).separate(signal, args.query, sample_rate=sample_rate)
    write_wav(args.output, estimate, sample_rate=sample_rate)
    print(f"wrote {args.output} ({estimate.size} samples @ {sample_rate} Hz)")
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
    separate.add_argument("-o", "--output", required=True, help="path to write the result WAV")
    separate.add_argument("--method", choices=["mask", "nmf"], default="mask")
    separate.add_argument("--floor", type=float, default=0.0, help="minimum mask value in [0, 1]")
    separate.add_argument("--mask-power", type=float, default=2.0, help="mask sharpening exponent")
    separate.set_defaults(func=_cmd_separate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    result: int = func(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
