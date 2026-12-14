"""Run isolated experiments on full local Palisade rlogs."""

import argparse
from pathlib import Path

from openpilot.tools.lane_center.experiment.evaluate import analyze
from openpilot.tools.lane_center.experiment.samples import read_route


def main():
  parser = argparse.ArgumentParser(description='Compare offline lane-centering policies on existing local recordings.')
  parser.add_argument('root', type=Path, help='directory containing ROUTE--segment folders')
  parser.add_argument('route', help='route number or complete route prefix')
  parser.add_argument('--last', type=int, help='last segment, inclusive')
  parser.add_argument('--out', type=Path, required=True, help='new local output directory')
  args = parser.parse_args()
  if args.out.exists():
    parser.error('Choose a new output directory')
  try:
    samples = read_route(args.root, args.route, args.last)
    print(f'Read {len(samples.recording.segments)} segments. Checking the reference.', flush=True)
    report = analyze(samples, args.out)
  except (ValueError, OSError) as error:
    parser.error(str(error))
  print(report['scope'])
  for name, counts in report['variants'].items():
    print(f"{name}   changed outputs {counts['changed']}   new clipping at dense starts {counts['dense_clip']}   follow-up {counts['tail_clip']}")
  print(args.out / 'summary.csv')


if __name__ == '__main__':
  main()
