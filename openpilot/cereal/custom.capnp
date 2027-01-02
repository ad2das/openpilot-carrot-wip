using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

# you can rename the struct, but don't change the identifier
struct CarrotMan @0x81c2f05a394cf4af {
	activeCarrot @0 : Int32;
	nRoadLimitSpeed @1 : Int32;
	remote @2 : Text;
	xSpdType @3 : Int32;
	xSpdLimit @4 : Int32;
	xSpdDist @5 : Int32;
	xSpdCountDown @6 : Int32;
	xTurnInfo @7 : Int32;
	xDistToTurn @8 : Int32;
	xTurnCountDown @9 : Int32;
	atcType @10 : Text;
	vTurnSpeed @11 : Int32;
	szPosRoadName @12 : Text;
	szTBTMainText @13 : Text;
	desiredSpeed @14 : Int32;
	desiredSource @15 : Text;
	carrotCmdIndex @16 : Int32;
	carrotCmd @17 : Text;
	carrotArg @18 : Text;
	xPosLat @19 : Float32;
	xPosLon @20 : Float32;
	xPosAngle @21 : Float32;
	xPosSpeed @22 : Float32;
	trafficState @23 : Int32;
	nGoPosDist @24 : Int32;
	nGoPosTime @25 : Int32;
	szSdiDescr @26 : Text;
	naviPaths @27 : Text;
	leftSec @28 : Int32;
	vehicleNaviActive @29 : Bool;
	vehicleNaviSpeed @30 : Int32;
	vehicleNaviSectionActive @31 : Bool;
	vehicleNaviAvailable @32 : Bool;
	xTurnInfoNext @33 : Int32;
	xDistToTurnNext @34 : Int32;
	# 0 = external navi DETECT, 1 = carrotTlv device detector.
	trafficStateSrc @35 : Int32;
	# W139c carrotTlv.relevantDetSupport passed through by the fusion (0 when not TLV).
	tlvDetSupport @36 :UInt8;
	# WTOP1 top-exit red hold active (carrot_serv tlv_top_exit) while the src-1 red is held; the C3X prompts a manual start.
	tlvTopExit @37 :Bool;
	# Fused monocular range (metres) to the relevant TLV light (0 when unknown or not TLV).
	tlvRangeM @38 :Float32;
	# Road limit for the C3X sign while no phone navigation is connected, kph: the last sign on the car's own cluster.
	# 0 = none known (no sign), -1 = this car sends none or a phone is connected (show nRoadLimitSpeed). Display only.
	vehicleRoadLimit @39 :Int32 = -1;
	# carrotTlv.beforeTurn that trafficState goes with: a plain green at this light is a go although the route turns left.
	tlvBeforeTurn @40 :Bool;
	# carrotTlv.relevantProven that trafficState goes with.
	tlvProven @41 :Bool;
	# carrotTlv.wideGreen: a chime only, never a start.
	tlvWideGreen @42 :Bool;
	# Counts with trafficState 3 only: that light shows green and arrow at once, straight on and left are both a go.
	tlvGreenArrow @43 :Bool;
	# True only while trafficState == 1 (src 1) comes from an early sibling-bar TLV yellow before single-head confirmation.
	tlvYellow @44 :Bool;
}

struct CarrotNaviState @0xaedffd8f31e7b55d {
	schemaVersion @0 :UInt16;
	generation @1 :UInt64;
	sessionId @2 :Text;
	publishMonoTimeNanos @3 :UInt64;
	connected @4 :Bool;
	vehicle @5 :Vehicle;
	guidanceCurrent @6 :Guidance;
	guidanceNext @7 :Guidance;
	laneCurrent @8 :Lane;
	laneAhead @9 :List(Lane);
	speed @10 :Speed;
	trafficSignal @11 :TrafficSignal;
	crossroad @12 :Crossroad;
	route @13 :Route;
	navigationStatus @14 :NavigationStatus;

	struct ItemMeta {
		present @0 :Bool;
		sequence @1 :UInt64;
		sourceTimestampMillis @2 :UInt64;
		receivedMonoTimeNanos @3 :UInt64;
	}

	struct Vehicle {
		meta @0 :ItemMeta;
		latitude @1 :Float64;
		longitude @2 :Float64;
		headingDeg @3 :Float32;
		speedKph @4 :Float32;
		roadName @5 :Text;
		virtualGps @6 :Bool;
		# Without a destination: the road that the app expects the car to follow.
		roadAhead @7 :List(Coordinate);
	}

	struct Guidance {
		meta @0 :ItemMeta;
		distanceM @1 :Int32;
		timeSec @2 :Int32;
		turnType @3 :Int32;
		roadName @4 :Text;
		mainText @5 :Text;
		nearDirection @6 :Text;
		midDirection @7 :Text;
		farDirection @8 :Text;
		pointValid @9 :Bool;
		latitude @10 :Float64;
		longitude @11 :Float64;
	}

	struct Lane {
		meta @0 :ItemMeta;
		count @1 :Int16;
		distanceM @2 :Int32;
		visible @3 :Bool;
		lanePlay @4 :Bool;
		currentLane @5 :Int16;
		turnCode @6 :Int32;
		turnInfo @7 :List(Int16);
		etcInfo @8 :List(Int16);
		available @9 :List(Int16);
		guideLineColor @10 :Int16;
		roadCategory @11 :Int16;
		voiceCode @12 :Int16;
	}

	struct Speed {
		meta @0 :ItemMeta;
		currentKph @1 :Float32;
		roadLimitValid @2 :Bool;
		roadLimitKph @3 :Int16;
		sdiPresent @4 :Bool;
		sdiType @5 :Int32;
		sdiDistanceM @6 :Int32;
		sdiSpeedLimitKph @7 :Int16;
		sectionPresent @8 :Bool;
		sectionActive @9 :Bool;
		sectionSpeedLimitKph @10 :Int16;
		sectionAverageKph @11 :Float32;
		sectionOverallAverageKph @12 :Float32;
		sectionRemainingDistanceM @13 :Float32;
		sectionRemainingTimeSec @14 :Int32;
		sectionProgress @15 :Float32;
		sectionSuspended @16 :Bool;
		sectionOffRoute @17 :Bool;
		sdiSectionType @18 :Int32;
		sdiBlockType @19 :Int32;
		sdiBlockSpeedKph @20 :Int16;
		sdiBlockDistanceM @21 :Int32;
		secondarySdiPresent @22 :Bool;
		secondarySdiType @23 :Int32;
		secondarySdiDistanceM @24 :Int32;
		secondarySdiSpeedLimitKph @25 :Int16;
		secondarySdiSectionType @26 :Int32;
		secondarySdiBlockType @27 :Int32;
		secondarySdiBlockSpeedKph @28 :Int16;
		secondarySdiBlockDistanceM @29 :Int32;
	}

	struct TrafficSignal {
		meta @0 :ItemMeta;
		visible @1 :Bool;
		distanceM @2 :Int32;
		source @3 :Text;
		redValid @4 :Bool;
		redOn @5 :Bool;
		redRemainSec @6 :Int16;
		leftValid @7 :Bool;
		leftOn @8 :Bool;
		leftRemainSec @9 :Int16;
		greenValid @10 :Bool;
		greenOn @11 :Bool;
		greenRemainSec @12 :Int16;
		rightValid @13 :Bool;
		rightOn @14 :Bool;
		rightRemainSec @15 :Int16;
		uturnValid @16 :Bool;
		uturnOn @17 :Bool;
		uturnRemainSec @18 :Int16;
		uiCounterValid @19 :Bool;
		uiCounterRemainSec @20 :Int16;
	}

	struct Crossroad {
		meta @0 :ItemMeta;
		visible @1 :Bool;
		distanceM @2 :Int32;
		imageCode @3 :Int32;
		imageUrl @4 :Text;
	}

	struct Coordinate {
		latitude @0 :Float64;
		longitude @1 :Float64;
	}

	struct Route {
		meta @0 :ItemMeta;
		remainingDistanceM @1 :Int32;
		remainingTimeSec @2 :Int32;
		movedDistanceM @3 :Int32;
		movedTimeSec @4 :Int32;
		totalDistanceM @5 :Int32;
		polyline @6 :List(Coordinate);
	}

	struct NavigationStatus {
		meta @0 :ItemMeta;
		mode @1 :Text;
		guidanceActive @2 :Bool;
		offRoute @3 :Bool;
		routePresent @4 :Bool;
	}
}

struct CarrotNaviMedia @0xf35cc4560bbf6ec2 {
	schemaVersion @0 :UInt16;
	sessionId @1 :Text;
	kind @2 :Text;
	name @3 :Text;
	sequence @4 :UInt64;
	sourceTimestampMillis @5 :UInt64;
	receivedMonoTimeNanos @6 :UInt64;
	present @7 :Bool;
	messageType @8 :UInt8;
	formatOrReason @9 :UInt8;
	flags @10 :UInt16;
	width @11 :UInt16;
	height @12 :UInt16;
	reason @13 :Text;
	payload @14 :Data;
}

struct CustomReserved3 @0xda96579883444c35 {
}

struct CustomReserved4 @0x80ae746ee2596b11 {
}

struct CustomReserved5 @0xa5cd762cd951a455 {
}

struct CustomReserved6 @0xf98d843bfd7004a3 {
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

struct CustomReserved8 @0xf416ec09499d9d19 {
}

struct CustomReserved9 @0xa1680744031fdb2d {
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct CarrotTlv @0xa4f1eb3323f5f582 {
	status @0 : Status;
	suspendReason @1 : Text;
	view @2 : View;
	inferMs @3 : Float32;
	procMs @4 : Float32;
	droppedFrames @5 : UInt32;
	# Full-frame pixel boxes. When relevantTrackId >= 0, dets[0] is the
	# relevant track's detection for the current frame whenever it exists.
	dets @6 : List(Det);
	state @7 : State;
	stateConf @8 : Float32;
	relevantTrackId @9 : Int32;
	# Same-track green (W74D): the relevant track was confirmed red/redLeft
	# within the last 120 s and is now confirmed green/greenLeft/left. A TLV
	# green/left start edge is only valid from the same tracked light.
	goAfterRed @10 :Bool;
	# W99 CPU credit budget telemetry (tlvd local scheduling only).
	cpuCredit @11 :Float32;
	cpuDuty @12 :Float32;
	detHz @13 :Float32;
	clsHz @14 :Float32;
	detCostMs @15 :Float32;
	clsCostMs @16 :Float32;
	skippedBudget @17 :UInt32;
	tailGated @18 :UInt32;
	# W136: the relevant track's ego-predicted full-frame box for this frame (valid when relevantTrackId >= 0;
	# zero box otherwise). Unlike dets[0] it never falls back to an unrelated detection.
	relevantBox @19 :Det;
	# W139c detector matches (and creation) of the relevant track in the last 2.5 s.
	relevantDetSupport @20 :UInt8;
	# W139c cumulative frames an already-confirmed red was sustained by a red vote on the relevant track.
	redSustain @21 :UInt32;
	# Latest lamp vote of the relevant track at publish time.
	relevantVoteCls @22 :Int8;
	relevantVoteProb @23 :Float32;
	relevantVoteAgeMs @24 :UInt16;
	# Maintains a release already accepted by the consumer across weak
	# compatible votes. This flag alone cannot initiate a new release.
	relevantReleased @25 :Bool;
	# Fused monocular range (metres) to the relevant track (width + calibrated grade-compensated elevation; 0 when unknown).
	relevantRangeM @26 :Float32;
	# Only a current run of four matching votes at >= 0.75 can supply a
	# movement. A held indication or an older producer defaults to none.
	releaseMovement @27 :ReleaseMovement;
	# The followed light stands at a crossing before the route's left turn: the turn does not count for state,
	# goAfterRed and releaseMovement of this message. Never together with relevantReleased.
	beforeTurn @28 :Bool;
	# The relevant track is a standing signal: its pictures look like one and it comes closer as a standing object does.
	relevantProven @29 :Bool;
	# Cars far ahead in the far view, full-frame pixels, cls 0. radard uses them for the lane of far radar cars
	# (car_sight.py). A message with a new look has the id of its road camera frame, every other message has 0 and no boxes.
	carFrameId @30 :UInt32;
	cars @31 :List(Det);
	carsMs @32 :Float32;
	carsX0 @33 :Float32;	# left and top edge of the 640 x 320 view: a box on an edge is cut off
	carsY0 @34 :Float32;
	carsLight @35 :Float32;	# mean of the view, 0 to 255; below 30 it is dark
	# The red that has left the road camera's picture is green in the wide one (tlv/widecam.WideGreen). For 2 s.
	wideGreen @36 :Bool;
	# Relevant track shows green and left arrow at once with fresh, unmixed GREEN_LEFT votes after red (for late-blinker start).
	greenArrow @37 :Bool;
	# True while state == yellow comes solely from sibling-bar sharing before single-head confirmation.
	earlyYellow @38 :Bool;

	enum ReleaseMovement {
		none @0;
		straight @1;
		left @2;
	}

	enum Status {
		off @0;
		running @1;
		suspended @2;
		error @3;
	}

	# Not far/near: C++ would emit FAR, which libjpeg defines as a macro.
	enum View {
		farView @0;
		nearView @1;
	}

	enum State {
		none @0;
		red @1;
		yellow @2;
		green @3;
		left @4;
		redLeft @5;
		greenLeft @6;
		# Graded state (CONTRACT.md High-speed approach): one strong red
		# detection (score >= 0.6) on the relevant track, not yet confirmed.
		redLikely @7;
	}

	struct Det {
		cls @0 : UInt8;
		score @1 : Float32;
		x1 @2 : Float32;
		y1 @3 : Float32;
		x2 @4 : Float32;
		y2 @5 : Float32;
	}
}
