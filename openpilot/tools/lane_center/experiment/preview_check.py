"""Run PC-only paired lane-return experiments. Never connects to a vehicle."""

import argparse
from pathlib import Path


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  replay = commands.add_parser('replay', help='read an existing Palisade rlog and test local changes in pose')
  forecast = commands.add_parser('forecast', help='score 1.5 s camera-relative forecasts with delayed updates')
  response = commands.add_parser('response', help='measure steering response error using recorded outputs only')
  motion = commands.add_parser('motion', help='time the paired response using a model fitted on other drives')
  motion.add_argument('--reference', action='append', nargs=2, required=True, metavar=('DRIVE', 'LAST'), help='supply at least two different reference drives')
  for command in (replay, forecast, response, motion):
    command.add_argument('root', type=Path, help='directory containing ROUTE--segment folders')
    command.add_argument('route', help='route number or complete prefix')
    command.add_argument('--last', type=int, help='last segment to read, inclusive')
  replay.add_argument('--stress', action='store_true', help='also vary steering response and add common recorded measurement disturbances')
  replay.add_argument('--stress-all', action='store_true', help='include --stress and repeat the recorded disturbance test at every valid start phase')
  for command in (replay, motion):
    command.add_argument('--forecast-return', action='store_true', help='test a bounded correction when delayed forecasts predict persistent drift')
    command.add_argument('--anchor-history', action='store_true', help='also preserve a possible stationary position from before the replay window')
    command.add_argument('--bend-exit', action='store_true', help='withhold support when the bend eases and the path leaves the return band again')
  replay.add_argument('--passages', action='store_true', help='follow each drift through its end and the next second from four fixed start times')
  replay.add_argument('--exposure', action='store_true', help='also measure drift during each overlap with an observed episode')
  simulate = commands.add_parser('simulate', help='exercise both controllers in generated closed-loop scenarios')
  curves = commands.add_parser('curves', help='compare three closed loops with identical bend previews and independent later disturbances')
  simulate.add_argument('--mixed', action='store_true', help='also run the seeded combinations of load, delay, sensor error and intervention')
  challenge = commands.add_parser('challenge', help='compare ordinary preview and handover in mirrored generated scenes')
  challenge.add_argument('--blocks', type=int, default=32, help='number of matched groups, each with 16 scenes')
  challenge.add_argument('--seed', type=int, default=0, help='nonnegative generator seed')
  for command in (replay, simulate):
    command.add_argument('--handover', action='store_true', help='try earlier feasible release of residual effort during driver contact')
  for command in (replay, simulate, challenge, curves, forecast, response, motion):
    command.add_argument('--out', type=Path, required=True, help='a new local output directory')
  args = parser.parse_args(argv)
  if args.out.exists():
    parser.error('Choose a new output directory')
  if args.command == 'replay' and args.passages and args.forecast_return:
    parser.error('Long passages cannot reuse a learned return forecast fitted to the unmodified drive')
  from openpilot.tools.lane_center.experiment import preview

  design = preview.HANDOVER if getattr(args, 'handover', False) else preview.BOTH
  try:
    if args.command == 'motion':
      from openpilot.tools.lane_center.experiment import motion_check

      report = motion_check.analyze(
        args.root,
        args.route,
        args.last,
        args.reference,
        args.out,
        anchor_history=args.anchor_history,
        forecast_return=args.forecast_return,
        bend_exit=args.bend_exit,
      )
      print(report['scope'])
      print('Simulated starts', report['compared'], 'of', report['total'])
      print(args.out / 'fidelity.csv')
      print(args.out / 'timing.csv')
    elif args.command == 'response':
      from openpilot.tools.lane_center.experiment import response_check
      from openpilot.tools.lane_center.experiment.samples import read_route

      report = response_check.analyze(read_route(args.root, args.route, args.last), args.out)
      print(report['scope'])
      print('Paired start times', report['starts'])
      print(args.out / 'errors.csv')
      print(args.out / 'horizons.csv')
    elif args.command == 'forecast':
      from openpilot.tools.lane_center.experiment import forecast_check
      from openpilot.tools.lane_center.experiment.samples import read_route

      report = forecast_check.analyze(read_route(args.root, args.route, args.last), args.out)
      print(report['scope'])
      print('Matched frames', report['matched'])
    elif args.command == 'challenge':
      from openpilot.tools.lane_center.experiment.challenge import evaluate

      report = evaluate(args.out, args.blocks, args.seed)
      print(report['scope'])
      print('Scenes', report['results']['all']['scenes'])
    elif args.command == 'curves':
      from openpilot.tools.lane_center.experiment import curves as bend_test

      report = bend_test.evaluate(args.out)
      print(report['scope'])
      print('Synthetic scenes', report['scenes'])
      print(args.out / 'groups.csv')
    elif args.command == 'simulate':
      from openpilot.tools.lane_center.experiment.scenarios import evaluate

      report = evaluate(args.out, args.mixed, design=design)
      print('Generated scenarios only. See scenarios.csv for paired outcomes.')
      print('Pairs', report['pairs'])
    else:
      from openpilot.tools.lane_center.experiment.preview_eval import analyze
      from openpilot.tools.lane_center.experiment.samples import read_route

      samples = read_route(args.root, args.route, args.last)
      print(f'Read {len(samples.recording.segments)} segments. Checking the reference.', flush=True)
      report = analyze(
        samples,
        args.out,
        stress=args.stress,
        stress_all=args.stress_all,
        design=design,
        forecast_return=args.forecast_return,
        exposure=args.exposure,
        anchor_history=args.anchor_history,
        bend_exit=args.bend_exit,
        passages=args.passages,
      )
      print(report['scope'])
      print('Eligible starts before scoring', report['common'])
      if args.passages:
        totals = report['passages']
        print('Episodes with four complete starts', totals['complete'], 'of', totals['observed'])
        print(args.out / 'passages.csv')
      if args.forecast_return:
        for name, result in report['proposals_on_recorded_inputs'].items():
          print('Changed proposal ticks on recorded inputs', name, result['forecast_difference']['ticks'])
      if args.exposure:
        overlap = report['exposure']['1s']
        print('Episodes with at least one second of paired observations', overlap['scored_events'], 'of', overlap['observed_events'])
      for name in ('extra_clip', 'freeze', 'saturation', 'critical', 'negative'):
        print('All start phases', name, report['dense'][name])
      if args.stress or args.stress_all:
        for name, check in report['stress'].items():
          varied = check['varied']
          print(name, 'starts with additional clips or freezes during 2 s', varied['extra_clip'], varied['freeze'])
          if 'followup' in check:
            tail = check['followup']['varied']
            print(name, 'with a different delivered output at 9-10 s', tail['output_final'], 'of', tail['complete_active'])
  except (ValueError, OSError) as error:
    parser.error(str(error))
  print(args.out / 'audit.json')


if __name__ == '__main__':
  main()
