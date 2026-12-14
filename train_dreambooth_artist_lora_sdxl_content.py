"""Train an Artist-LoRA content adapter from one reference image."""

from train import main, parse_args as _parse_args


def parse_args(input_args=None):
    return _parse_args("content", input_args)


if __name__ == "__main__":
    main(parse_args())
