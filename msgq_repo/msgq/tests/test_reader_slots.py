import re
import subprocess
import sys
import threading
import unittest
from pathlib import Path

import msgq
from msgq.tests.test_messaging import random_sock

NUM_READERS = int(re.search(r"#define NUM_READERS (\d+)", (Path(__file__).parents[1] / "msgq.h").read_text()).group(1))


def subscribe_in_finished_thread(sock, keep):
  t = threading.Thread(target=lambda: keep.append(msgq.sub_sock(sock, timeout=100)))
  t.start()
  t.join()


@unittest.skipUnless(sys.platform == "linux", "needs tkill")
class TestReaderSlots(unittest.TestCase):

  def setUp(self):
    self.name = random_sock()
    self.pub = msgq.pub_sock(self.name)
    self.live = msgq.sub_sock(self.name, conflate=False, timeout=100)

  def test_dead_readers_do_not_evict_live_one(self):
    # three times as many short-lived readers as slots, one message in flight at every subscribe
    dead = []
    for i in range(3 * NUM_READERS):
      msg = b"m%d" % i
      self.pub.send(msg)
      subscribe_in_finished_thread(self.name, dead)
      assert self.live.receive() == msg, f"lost the message in flight at reader {i + 2}"

  def test_restarting_process_does_not_evict_live_reader(self):
    # like a UI crash loop: the reader's whole process ends without closing the socket
    code = f"import msgq, os; [msgq.sub_sock({self.name!r}) for _ in range(10)]; os._exit(1)"
    for i in range(6):
      msg = b"p%d" % i
      self.pub.send(msg)
      subprocess.run([sys.executable, "-c", code], check=False)
      assert self.live.receive() == msg, f"lost the message in flight at restart {i}"

  def test_new_reader_in_a_reused_slot_works(self):
    dead = []
    for _ in range(NUM_READERS - 1):
      subscribe_in_finished_thread(self.name, dead)
    new = msgq.sub_sock(self.name, conflate=False, timeout=100)
    assert new.receive() is None  # nothing older than the subscription
    for i in range(5):
      msg = b"n%d" % i
      self.pub.send(msg)
      assert new.receive() == msg
      assert self.live.receive() == msg

  def test_all_readers_alive_still_evicts(self):
    alive = [msgq.sub_sock(self.name, conflate=False, timeout=100) for _ in range(NUM_READERS - 1)]
    extra = msgq.sub_sock(self.name, conflate=False, timeout=100)
    self.pub.send(b"first")
    assert extra.receive() == b"first"
    for s in (self.live, *alive[:3]):  # evicted readers reconnect at their next read
      assert s.receive() is None
    self.pub.send(b"second")
    for s in (self.live, *alive[:3], extra):
      assert s.receive() == b"second"


if __name__ == "__main__":
  unittest.main()
