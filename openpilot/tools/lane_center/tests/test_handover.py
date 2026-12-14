"""Driver release, physical sensor separation and reproducibility of the desktop challenge."""

import csv
import json

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import challenge, preview, preview_check, preview_eval, scenarios
from openpilot.tools.lane_center.tests.test_preview import case, schedule


@pytest.mark.parametrize('side', [-1, 1])
def test_release_requires_every_pending_position(side):
  # The issued sequence can be seen as 3, 6 or 0 units. At the two outer
  # times the neutral request fits. The middle possibility would freeze.
  sensed = side * 3 / preview.UNIT
  sent = side * np.array([6.0, 0.0, np.nan]) / preview.UNIT
  assert preview.can_release(0.0, sensed, -110.0 * side, sent, 0, 0)
  assert preview.can_release(0.0, 0.0, -110.0 * side, sent, 2, 2)
  assert not preview.can_release(0.0, sensed, -110.0 * side, sent, 0, 2)
  assert preview.can_release(0.0, sensed, -110.0 * side, sent, 1, 2)
  assert not preview.can_release(side * 3.5 / preview.UNIT, 0.0, 0.0, sent, 0, 0)
  assert not preview.can_release(side / preview.UNIT, 0.0, -270.0 * side, sent, 0, 0)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize(('initial', 'contact', 'polarity', 'release'), [(4, True, -1, True), (5, True, -1, False), (4, False, -1, False), (4, True, 1, False)])
def test_handover_only_cancels_reachable_opposing_effort(side, initial, contact, polarity, release):
  t = case().ticks[150]
  t.contact = contact
  t.driver = polarity * side * 110.0
  sent = np.array([side * initial / preview.UNIT, np.nan])
  data = preview.trace(2, 2, 0.0)
  data.neutral[:] = [side * (initial - 4) / preview.UNIT, 0.0]
  data.addition[0] = 4 * side / preview.UNIT
  old, a = preview.issue(t, 1, 0, sent, sent[0], data.neutral[0], data, 0.0, True, preview.BOTH)
  new, b = preview.issue(t, 1, 0, sent, sent[0], data.neutral[0], data, 0.0, True, preview.HANDOVER)
  assert old * side > 0.0
  assert a == b
  assert new == data.addition[1] == (0.0 if release else old)


def test_handover_does_not_admit_more_proposals():
  c = case()
  simple = schedule(c)
  alternative = schedule(c, preview.HANDOVER)
  np.testing.assert_array_equal(simple.allowed, alternative.allowed)
  np.testing.assert_array_equal(simple.urgent, alternative.urgent)
  with pytest.raises(ValueError, match='same preview design'):
    preview_eval.compare([c, c], [simple, alternative], None, None, None, None, None)


@pytest.mark.parametrize('side', [-1, 1])
def test_clearing_contact_residual_does_not_cancel_a_pending_delivery(side):
  scene = scenarios.Scene(initial=0.22 * side, block=scenarios.HAND, delay=2, takeover=101)
  a = scenarios.pair(scene, 400, preview.BOTH)
  b = scenarios.pair(scene, 400, preview.HANDOVER)
  assert (a['opposed_residual'], b['opposed_residual']) == (1, 0)
  assert (a['opposed_output'], b['opposed_output']) == (2, 1)
  assert b['new_pressure'] == b['residual_grew'] == 0


def test_grid_changes_feedback_and_leaves_physical_motion_continuous():
  exact = scenarios.Scene(bend=0.327, delay=3, initial=0.21)
  quantized = exact._replace(quantum=0.016, phase=0.25)
  assert scenarios.readback(exact, 0.328) == 0.328
  assert scenarios.readback(quantized, 0.328) == pytest.approx(0.332)
  a = scenarios.drive(exact, n=155)
  b = scenarios.drive(quantized, n=155)
  # Roll and initial torque are shared, even though the first
  # controller request sees a different wheel measurement.
  np.testing.assert_array_equal(a[:4, scenarios.ACCELERATION], b[:4, scenarios.ACCELERATION])
  assert a[0, scenarios.REQUEST] != b[0, scenarios.REQUEST]
  assert np.any(a[:, scenarios.OUTPUT] != b[:, scenarios.OUTPUT])
  assert b[0, scenarios.ACCELERATION] != scenarios.readback(quantized, b[0, scenarios.ACCELERATION])


@pytest.mark.parametrize(('quantum', 'phase'), [(-1e-3, 0.0), (1e-12, 0.0), (0.03, -0.51), (0.02, 0.51), (0.0, np.nan)])
def test_invalid_measurement_grid(quantum, phase):
  with pytest.raises(ValueError):
    scenarios.drive(scenarios.Scene(quantum=quantum, phase=phase), n=100)


def test_unassisted_and_contact_comparisons_are_distinct():
  scene = scenarios.Scene(block=scenarios.HAND)
  a = np.zeros((5, scenarios.NEUTRAL + 1))
  a[:, scenarios.DRIVER] = [0, 110, 110, 110, 0]
  b = a.copy()
  a[:, scenarios.OUTPUT] = np.array([0, 4, -2, 1, 0]) / preview.UNIT
  b[:, scenarios.OUTPUT] = np.array([0, 1, -3, 6, -7]) / preview.UNIT
  scored = scenarios.score_pair(scene, a, b)
  assert scored['opposed_residual'] == 0
  assert scored['opposed_output'] == 2
  assert scored['stronger'] == 1
  assert scored['opposed_peak'] == 3
  assert scored['peak_output_difference'] == 5
  with pytest.raises(ValueError, match='matching'):
    scenarios.score_pair(scene, a[:-1], b)


def test_mirrored_cases_keep_clock_and_reverse_all_signed_terms():
  cases = list(challenge.cases(2, 413))
  assert len(cases) == 32 and cases == list(challenge.cases(2, 413))
  for i in (0, 8, 16, 24):
    for a, b in zip(cases[i : i + 4], cases[i + 4 : i + 8], strict=True):
      assert a[:2] == b[:2]
      left, right = a[-1], b[-1]
      assert left.delay == right.delay and left.takeover == right.takeover
      for key in ('initial', 'bend', 'bank', 'drift', 'bias', 'phase', 'sensor', 'disturbance'):
        assert getattr(left, key) == -getattr(right, key)


def test_challenge_cli(tmp_path):
  dest = tmp_path / 'paired'
  args = ['challenge', '--blocks', '1', '--seed', '57', '--out', str(dest)]
  preview_check.main(args)
  audit = json.loads((dest / 'audit.json').read_text())
  assert audit['preview']['handover'] is False and audit['handover']['handover'] is True
  with (dest / 'comparisons.csv').open(newline='', encoding='utf-8') as file:
    rows = list(csv.DictReader(file))
  assert len(rows) == audit['results']['all']['scenes'] == 16
  assert all(row['changed'] == 'False' for row in rows if row['event'] in ('none', 'avoid'))
  with pytest.raises(SystemExit):
    preview_check.main(args)
  with pytest.raises(SystemExit):
    preview_check.main(['challenge', '--blocks', '0', '--out', str(tmp_path / 'bad')])
  assert not (tmp_path / 'bad').exists()
