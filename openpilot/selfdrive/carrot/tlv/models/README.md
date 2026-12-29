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

## Message board network

`tl_board.onnx` (sha256 d3a0c8b06d37e21c02304ddc9aec4039224eb2abde3aede628acfd5bc8689534, 387 KB, float32)
answers one question about a light that was read as red: is it part of a message board? Input `crop`:
uint8 RGB `[n,3,80,176]`, made by `board_net.crop_into`. Output `score`: `[n]`, a board above
about 1.5. The score is only recorded (`board_score` in the vote records), nothing acts on it. `board_ms` is its time in that frame.
Five plain convolutions, trained with the answers of a larger network (MobileNetV3-small), then
once more with the real signals it had doubts about, with copies of single lamps set in a row and
with smeared pictures, as in a turn.

- The file is trained on all road photos of the recorder, both cars, 2026-10-16 to 12-29: 1,286 photos
  of 807 boards and 14,719 of real signals, truck lamps, signs and shop lights. It has no days left to
  test on, so the numbers below are from the same recipe with days left out, at 1.5 and below 0.08 rad/s.
- Trained up to 12-11, tested on 12-12 to 12-29: 82 % of the photos of boards found, 2 photos of real
  reds taken for a board, no real red twice.
- One day in four left out, four times: 74 to 80 % of the photos of boards. One of the four took a real red
  with a left arrow for a board twice (day, 52 km/h, white plates beside it on the mast). Before the
  smeared pictures another one did (night, 33 km/h, gentle bend). That is why the score decides nothing.
- Boards of a kind that is not in the training are mostly missed (2 of 164 photos of the triangle board found,
  56 of 249 of the winter boards, with those left out). Add photos and train again; do not lower the limit.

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
