"""R10 taste-preserving Attn-only LoRA training wrapper (defaults to clean_modern_v10)."""
import r10_common  # noqa: F401
from r10_common import CLEAN_V10, RUNS
import r8_train_lora as t8


def parse_args(argv=None):
    args = t8.parse_args(argv)
    if args.data_dir == t8.CLEAN_V8:
        args.data_dir = CLEAN_V10
    if not args.parity_check and args.out_dir == t8.RUNS / args.run_name:
        args.out_dir = RUNS / args.run_name
    return args


if __name__ == "__main__":
    t8.main(parse_args())
