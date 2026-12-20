"""Compare aliased, swapped and copied Scarab recurrent state buffers on CPU."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.cheddar_runtime import activate, load_bundle

SIZES = ((1928, 1208), (1344, 760))
STEPS = 12


def check(path, width, height):
  from openpilot.selfdrive.modeld.cheddar_adapter import CheddarAdapter
  from openpilot.selfdrive.modeld.generic_model_runtime import input_view

  adapters = {mode: CheddarAdapter(load_bundle(path), width, height) for mode in ('ALIAS', 'SWAP', 'COPY')}
  for mode, adapter in adapters.items():
    assert adapter.count == 2580
    adapter.bind_shared(adapter.packed)
    adapter.views['traffic_convention'][:] = [1, 0]
    adapter.views['action_t'][:] = [.3, .3]
    for name in ('tfm', 'big_tfm'):
      adapter.views[name][:] = np.diag([width / 512, height / 256, 1]).astype(np.float32)
    if mode == 'ALIAS':
      for name, next_name in adapter.state_pairs.items():
        state = adapter.queues[name]
        adapter.outputs[next_name] = input_view(state._buffer(), state.shape, state.dtype)
      adapter.swap_states = False
    elif mode == 'SWAP':
      assert adapter.swap_states
    else:
      adapter.swap_states = False
      for name, next_name in adapter.state_pairs.items():
        assert all(adapter.outputs[next_name]._buffer() is not queue._buffer() for queue in adapter.queues.values())

  rng = np.random.default_rng(20261220)
  frame_size = adapters['SWAP'].frame_size
  steps = [(rng.integers(0, 256, frame_size, dtype=np.uint8),
            rng.integers(0, 256, frame_size, dtype=np.uint8),
            int((step // 3) % 2 == 1)) for step in range(STEPS)]

  for step, (img, big_img, pulse) in enumerate(steps):
    results = {}
    for mode in ('ALIAS', 'SWAP', 'COPY'):
      adapter = adapters[mode]
      adapter.views['img'][:] = img
      adapter.views['big_img'][:] = big_img
      adapter.views['desire'][:] = 0
      adapter.views['desire'][1] = pulse
      result = adapter.run().copy()
      assert result.shape == (2580,), result.shape
      assert np.isfinite(result).all(), f'{mode} step {step} produced non-finite outputs'
      results[mode] = result
      if mode == 'COPY':
        for name, next_name in adapter.state_pairs.items():
          adapter.queues[name]._buffer().copy_from(adapter.outputs[next_name]._buffer())
    swap_diff = float(np.max(np.abs(results['SWAP'] - results['COPY'])))
    alias_diff = float(np.max(np.abs(results['ALIAS'] - results['COPY'])))
    print(f'Scarab {width}x{height} step {step:2d}: max|b-c|(SWAP-COPY)={swap_diff:g} '
          f'max|a-c|(ALIAS-COPY)={alias_diff:g}', flush=True)
    assert swap_diff == 0.0, f'SWAP differs from COPY at step {step}: {swap_diff}'
  print(f'Scarab {width}x{height}: {STEPS} steps SWAP==COPY exactly, all finite; PASS', flush=True)


def main(path):
  activate(path.parent / '.cheddar-runtime')
  for width, height in SIZES:
    check(path, width, height)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('model', type=Path)
  main(parser.parse_args().model)
