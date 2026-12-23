#pragma once

#include <algorithm>
#include <cstdint>

// All sensors share their supplies and frame sync, so one glitch can silence every
// camera at once. The request manager then sends no more SOF events and nothing in
// the kernel restarts the sensors: the process waits forever until a reboot.
// This only counts silence. A single late or missing camera never reaches it.
class CameraStall {
public:
  static constexpr int SILENT_POLLS = 3;    // consecutive 1 s polls without any camera event
  static constexpr int MAX_REOPENS = 3;     // give up on a permanent fault, keep polling
  static constexpr uint64_t STABLE_NS = 60 * 1000000000ULL;

  void event(uint64_t now) {
    silent_polls = 0;
    if (reopens > 0 && now - last_reopen > STABLE_NS) reopens = 0;
  }

  // Call when a poll timed out. Returns true when the cameras should be reopened.
  bool silent(uint64_t now) {
    if (++silent_polls < SILENT_POLLS || reopens >= MAX_REOPENS) return false;
    silent_polls = 0;
    ++reopens;
    last_reopen = now;
    return true;
  }

  int attempts() const { return reopens; }

private:
  int silent_polls = 0;
  int reopens = 0;
  uint64_t last_reopen = 0;
};

// The IFE counts frames from zero again after a reopen, but encoderd and loggerd split
// segments by frame ID. Continue from the last published frame, counting the lost time.
// encoderd advances one segment per frame, so a longer gap must not skip more than one.
class FrameIdSequence {
public:
  static constexpr uint64_t PERIOD_NS = 50 * 1000000ULL;  // 20 fps
  static constexpr uint64_t MAX_GAP = 1200;               // frames in one segment

  void restart() { restarting = true; }

  // One shared offset, so frames taken together keep the same ID on every camera.
  uint64_t next(uint64_t synced_id, uint64_t sof) {
    if (restarting) {
      restarting = false;
      if (last_sof > 0) {
        const uint64_t elapsed = sof > last_sof ? sof - last_sof : 0;
        offset = last_id + std::clamp<uint64_t>((elapsed + PERIOD_NS / 2) / PERIOD_NS, 1, MAX_GAP) - synced_id;
      }
    }
    last_id = synced_id + offset;
    last_sof = sof;
    return last_id;
  }

private:
  bool restarting = false;
  uint64_t offset = 0;
  uint64_t last_id = 0;
  uint64_t last_sof = 0;
};
