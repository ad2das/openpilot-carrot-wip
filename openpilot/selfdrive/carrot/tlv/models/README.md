# Bundled traffic-light models (fp32)

Bundled fp32 models: the r8s50a40 detector `tl_detector_r8s50a40.onnx`
(sha256 fc895608b547b0224080e0ee9f183bbfa9a5b441ce5ba381e722f4cc28939162) and the
r9 lamp `tl_lamp_r9.onnx` (sha256 665d3649c0392a6d306a822dfe905070e1149cea68f3e6c5b0cddfbd3dc38be7).
r8s50a40: single-class (any traffic-light lamp), 6 raw heads (r8s50a architecture, 40 epochs; W113); colour comes only from the r9 lamp classifier.
r9: trained on device-path crops (crops.py LampCropBuffer, 25 % pad, NV12) with ±25 % box jitter;
8-class lamp output (CONTRACT classes).
Trained on AI Hub traffic-light data for this device feature; not a general-purpose model.

## R9 variable batch

`tl_lamp_r9_batch.onnx` has the same weights and operations as `tl_lamp_r9.onnx`.
Only the leading dimension of the input and output and the final reshape
target change. The graph comparison in `tests/test_tlv_batch.py` reproduces
the export and checks the entire graph. The default CPU classifier checks
the SHA-256 of both bundled files and compares one through four crops
against the fixed graph on startup. It keeps the fixed graph on any
mismatch. If runtime inference fails or returns invalid scores, it reloads
the original graph once and retries the same frame at full size. Custom
models retain their configured shapes.

## Picture network

`tl_board.onnx` (sha256 3526db6602e244171d5aeb24cac131b09bbec3865fb134e5dc34b174e66c054f, 1891 KB, float32)
answers one question about a light that was read as red: is it something else than a signal (lamps
of trucks and buses, message boards, shop lights, signs, beacons)? Input `crop`: uint8 RGB `[n,3,80,176]`,
made by `board_net.crop_into`. Output `score`: `[n]`, above 0 something else is more likely.
`Track.other` keeps a new red from starting when two and more scores of the last 2 s and their mean are above 1. From
50 km/h a mean above 0 is enough, and a third picture is taken at once unless the first two show a signal (none above 0,
or a mean below -2). `no_signal` ends the red that is on. It takes the scores of all lights this red came from together:
four of the last 2 s, not one below 1 and with a mean above 2.5, and never after a single picture of the light looked at
last. A looser rule (three pictures, mean above 0) would have met 4 of 929 real signals from 50 km/h (one at night in rain);
this one meets none, not even with all scores 2 higher.
The red of a light that was yellow is held back only after two such sure scores.
Below 30 km/h a red counts whatever the scores say. The score is also written into the vote records (`board_score`,
time of the frame in `board_ms`).
About 30 ms per light are expected on the C3X: the network before it took 10 ms there (2,841 frames of 12-29 and 12-30)
and 3.3 times less than this one on a PC. `board_ms` in the vote records shows the real time.
Ten convolutions, trained for 16,000 steps with the answers of a larger network (ConvNeXt-T).

- Trained on 74,946 pictures of red looks, both cars, 2026-10-15 to 12-30: 53,110 of signals, 11,456 of
  other things, the rest unclear (only the larger network's answer is used for them). It has no days left to
  test on; the numbers below are from networks that did not see the days they were tested on.
- One picture, limit 1, one day in four left out: 0.83 and 0.63 % of the signals lost, 82 and 96 % of the other
  things found (two of the four groups of days; all four with 6,000 steps: 0.63 % and 91.5 %).
- The recorded votes of 17 days (1,839 km) through the real `FramePipeline.infer`, networks with 6,000 steps, seconds of
  red at 30 km/h and more. With the first rule (two scores above 1 at any speed, never ends a red): 585 s at lights that are
  no signal, 1,551 s at signals. With the rules above: 203 s and 1,550 s. All 93 stops at a red stayed. Five real reds
  begin 0.3 to 1.0 s later, one of them (12-29 21:00:20) in all three draws, none is gone. Few pictures were saved, so a look often has to use a
  picture again: its score is then drawn from 27,212 pairs of pictures of one light 0.3 to 1.0 s apart. The scores of
  two pictures 0.1 s apart differ as much as those of two half a second apart.
- Known real red lights that it holds back, label them as signals before the next training: 12-18 18:13:38 (night, 85 km/h,
  one round lamp, red 2.8 s later, 109 m before the car had almost stopped), 12-25 17:26:25 (K5, red with a green arrow, blurred).
- It is right from the first look: in the first 0.15 s of a red 92 % of the other things are found, later 90 to 97 %.
- By the hand-made labels alone 0.81 % of the pictures of signals are lost, and 4 of 1,011 lights would be held back.
  All four are wrong labels (a sign on a gantry, the lamps of a truck, a pair of warning lamps, a red glint beside a green signal).
  Of 641 lights that turned green later 14 would be, one of them a signal (12-23 10:25:28 by the car's clock, a red lamp seen
  double at 26 km/h, also wrong with the final network): label it as well.
- Trained on the Palisade only and tested on the K5: 2.1 % of the pictures of signals lost, 89 % of the other
  things found. All 19 stops of the K5 stayed; one red (12-26 15:26:38, many signs beside it) would have come 4.8 s
  later without the exception for a red after its yellow.
- The same roads are driven every day, so a network can learn the place instead of the light. In 40 % of the
  training pictures the surroundings are replaced by those of another picture or by black. Without that, 8 to 68 %
  of the signals were lost when the surroundings were replaced, with it 1.3 %. Keep it.
- Add pictures and train again when something new is read as red; do not lower the limit.

## DSP detector DLCs (for the SNPE DSP backend)

Checked on the C3X by the one-shot probe snpe3 (2026-10-21, since removed): on the Hexagon DSP both
run at ~16 ms median per frame and match the SNPE CPU float run on 35 real frames (23/23 dets).
Both take `img` NHWC `[1,320,640,3]` float 0..255 and
return one `heads` output `[1,273000]` that `tl_detector_r8s50a40_heads.json` splits into the six heads.

| file | source | quantizer | sha256 |
| --- | --- | --- | --- |
| `tl_detector_r8s50a40_f32.dlc` | `data/wsnpe6/det_f32.dlc` (float, 2,360,359 B) | SNPE 1.68 converter, float (unquantized) | 04b1d6845a40ed62fe393c2fdc363b999ee2739b1ee78d302b986679ad7ef25a |
| `tl_detector_r8s50a40_q.dlc` | `data/wsnpe6/det_q140a.dlc` (int8, 764,552 B) | SNPE 1.40.0.2130 | 996b7086bc27f274cadab97362e0632e2d104749ff66fa6b7eaad458d9b37367 |
| `tl_detector_r8s50a40_heads.json` | `data/wsnpe6/heads.json` (273000-float head split) | — | c3f82afb9917db156fd36967f63d062a740d89c5a07cfcd7582b32283c8e3966 |

## Car detector

`car_detector_q.dlc` (int8, sha256 21aaa4b5cbaaa367c2082fb1c86180a5abb0739bd201c11a972c061e574a216f, SNPE 1.40.0.2130) finds cars far ahead in the far view the light detector has
just looked at. `cars.py` runs it in a server of its own, `radar_motion/car_sight.py` uses the boxes for the lane of far
radar cars, `radar_motion/picture_closing.py` for standing and crawling cars the radar does not have yet. Same architecture, input and output heads as the light detector (0.56 M parameters, one class).

- Trained for 20,000 steps on 31,275 photos of 138 drives of both cars (10-15 to 12-30). The boxes come from yolo11m on the
  photo enlarged twice; at night, where it misses far cars, also from near cars shrunk to the size of far ones.
- 63 other drives, cars the radar had in our lane or the next one, found at 100-125 / 125-150 / 150-205 m:
  84 / 80 / 80 % by day, 74 / 67 / 62 % at night. Median error of the side 0.3 / 0.4 / 0.5 to 0.7 m; the radar is 0.5 to 1.9 m off there.
- With the whole rule on these drives (2,201 km, a photo every 1.1 s, the car looks every 0.4 s) the slow-down for 61 cars starts
  earlier than by the radar alone while engaged, without a pedal or a blinker. By eye on the photos 56 are in our lane, 1 is not,
  4 are unclear. The int8 network leaves out one of the unclear ones.
- The K5 in the dark, unseen drives: far cars found 84 / 80 / 78 % (Palisade 87 / 86 / 76 %), the usual error of the side is the
  same, errors above 1.7 m are 12 % (Palisade 8 %). It slows earlier for 8 more cars there, by eye 6 in our lane, 1 not (for
  0.05 s), 1 unclear, all in 2 drives. `carsLight` in the log tells which looks were dark.
- `picture_closing.py` needs no radar: the width of the box says how far a car is, its growth on the road we drive how fast we come
  nearer. Only by day, for standing or crawling cars on straight roads, and only when comfortable braking has to begin. Replay of 201 drives
  of both cars with a look every 0.4 s (3,078 km; boxes between two photos interpolated, three noise patterns): 36 or 37 reports take
  63 to 83 km/h off in all, 1 to 17 of them for nothing; 0 to 2 of 2 km/h or more for nothing. Nearly all on the Palisade: the K5
  has 2 reports in 694 km. Closed loop with the real planner on the 12 to 14 hard approaches with a report (of 81): hardest braking
  -3.2 to -3.3 instead of -3.4 to -3.6 m/s2 in the mean, 5 to 7 softer by 0.2 or more, none harder. Boxes carry 2 px of margin and an
  error of 0.85 px, near or far. In 489 simulated scenes of cars beside us, as fast as we are, towards us, on bridges and behind
  crests (100 runs each) the worst is a low truck in the next lane with a path that is 0.9 m wrong: a report in 7 % of the runs. Boxes that grow although the car does not come nearer are harder: with brake lights that add 20 % up to
  3 % of the runs, a van that merges into the box up to 9 %, and up to 73 % when it takes more than two seconds.
- 9,000 further steps with more night labels found 77 / 75 / 68 % at night and changed nothing in the drives.
