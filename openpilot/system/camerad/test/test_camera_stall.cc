#define CATCH_CONFIG_MAIN
#include "catch2/catch.hpp"

#include "system/camerad/cameras/camera_stall.h"

constexpr uint64_t SEC = 1000000000ULL;
constexpr uint64_t FRAME = FrameIdSequence::PERIOD_NS;

TEST_CASE("a late event does not reopen the cameras") {
  CameraStall stall;
  for (uint64_t t = 1; t < 1000; t += 3) {
    REQUIRE_FALSE(stall.silent(t * SEC));
    REQUIRE_FALSE(stall.silent((t + 1) * SEC));
    stall.event((t + 2) * SEC);
  }
}

TEST_CASE("route 587: every camera stops at once and stays silent") {
  CameraStall stall;
  stall.event(20 * SEC);
  REQUIRE_FALSE(stall.silent(21 * SEC));
  REQUIRE_FALSE(stall.silent(22 * SEC));
  REQUIRE(stall.silent(23 * SEC));
  REQUIRE(stall.attempts() == 1);
}

TEST_CASE("a permanent fault stops after the last attempt") {
  CameraStall stall;
  int reopened = 0;
  for (uint64_t t = 0; t < 600; ++t) reopened += stall.silent(t * SEC);
  REQUIRE(reopened == CameraStall::MAX_REOPENS);
}

TEST_CASE("only a long healthy run gives the attempts back") {
  CameraStall stall;
  uint64_t t = 0;
  auto stop = [&] {
    bool reopened = false;
    for (int i = 0; i < CameraStall::SILENT_POLLS; ++i) reopened |= stall.silent(t += SEC);
    return reopened;
  };
  auto run = [&](int seconds) { for (int i = 0; i < seconds * 20; ++i) stall.event(t += FRAME); };

  for (int i = 0; i < CameraStall::MAX_REOPENS; ++i) {
    REQUIRE(stop());
    run(10);
  }
  REQUIRE_FALSE(stop());

  run(61);
  REQUIRE(stop());
}

TEST_CASE("healthy frame IDs are not changed") {
  FrameIdSequence ids;
  for (uint64_t i = 0; i < 100; ++i) {
    REQUIRE(ids.next(i, SEC + i * FRAME) == i);  // road
    REQUIRE(ids.next(i, SEC + i * FRAME) == i);  // wide
  }
}

TEST_CASE("frame IDs continue after a reopen and count the lost time") {
  FrameIdSequence ids;
  uint64_t id = 0, sof = SEC;
  for (uint64_t i = 0; i < 240; ++i) id = ids.next(i, sof = SEC + i * FRAME);
  REQUIRE(id == 239);

  for (int reopen = 0; reopen < 2; ++reopen) {
    ids.restart();
    const uint64_t restart = sof + 4 * SEC + 7000000;  // the sync phase can move
    REQUIRE(ids.next(0, restart) == id + 80);
    REQUIRE(ids.next(0, restart) == id + 80);  // the same moment on the other camera
    REQUIRE(ids.next(1, restart + FRAME) == id + 81);
    id += 81;
    sof = restart + FRAME;
  }
}

TEST_CASE("a long silence skips one segment at most") {
  FrameIdSequence ids;
  REQUIRE(ids.next(700, SEC) == 700);
  ids.restart();
  REQUIRE(ids.next(0, 300 * SEC) == 700 + FrameIdSequence::MAX_GAP);
  REQUIRE(ids.next(1, 300 * SEC + FRAME) == 701 + FrameIdSequence::MAX_GAP);
}

TEST_CASE("a reopen before the first frame starts from the synced ID") {
  FrameIdSequence ids;
  ids.restart();
  REQUIRE(ids.next(0, 5 * SEC) == 0);
  REQUIRE(ids.next(1, 5 * SEC + FRAME) == 1);
}
