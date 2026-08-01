"""
100Hz wrapper for DERI-style Chapman/CSN LMDB preprocessing.

It uses the same official DERI split/labels and preprocessing as
preprocess_chapman.py, but downsamples 500Hz raw ECG to 100Hz
and stores [12, 1000] signals.

Run:
  python preprocess_chapman_100hz.py \
      --data_path /workspace/Chapman \
      --output_path /workspace/Chapman_DERI_100hz_lmdb \
      --overwrite
"""

from __future__ import annotations

import preprocess_chapman as base


def main() -> None:
    parser = base.build_argparser()
    parser.set_defaults(
        output_path="/workspace/Chapman_DERI_100hz_lmdb",
        source_sampling_rate=500,
        sampling_rate=100,
        target_length=1000,
    )
    args = parser.parse_args()
    base.preprocess(args)


if __name__ == "__main__":
    main()
