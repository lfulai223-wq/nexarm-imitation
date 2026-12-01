# Pick-and-place agent: design and file map

Handover notes for another agent working on `agent/`. They describe the working tree as of 2026-11-28 23:50. The full history,
including dead ends, is in `docs/roadmap.md` (Chinese, sections from 2026-11-25 onward). Sections 13 of `docs/report.md` and
the README's "A scripted grasp with Claude as the orchestrator" summarise it in English.

## 1. What it does

**Task.** One medicine box (white with blue print and a red/orange circle at one end) lies flat anywhere inside the area
bounded by four ArUco markers on the desk. The agent puts it into a white bin at the top right. The arm is a NexArm follower:
5 joints plus a gripper, bus servos, positions in counts (4096 per turn, centre 2048).

**Split of work.** No learned policy is involved.
- Claude Code is the orchestrator. It runs one shell command at a time, reads the JSON each command prints, looks at the
  images the commands save, and decides the next step. Its procedure and rules are in `agent/CLAUDE.md`.
- Python does all motion and perception. Claude can only call `./r <command>` (`agent/r` → `agent/robot.py`) and can never
  send joint angles.

**How to start.** `cd agent && claude`, then say "把药盒放进收纳盒". Claude Code loads `agent/CLAUDE.md` and
`agent/.claude/settings.json`. The settings auto-allow only the non-moving commands (`state`, `look`, `wrist`, `front`), so
every moving command asks the operator first.

**Timed demo mode.** `./r demo` is a separate, silent, Python-only loop for the live demonstration. It still exposes one
moving command to Claude/the shell, so the operator approves its start once; its internal steps call only the existing
safe command interface and never receive joint angles from Claude. It requires an open gripper, and first runs `recover`
(section 8) to bring the arm to park from wherever it measurably is.

## 2. Pipeline (current, "v3")

```
park ─▶ look ──(Claude reads image)──▶ hover ─▶ wrist ──(Claude reads ruler)──▶ align L R ─┐
                                                   ▲                                      │ moved
                                                   └──────────────────────────────────────┘
                                                                                          │ aligned
                                  look ◀── carry ◀── pick ◀───────────────────────────────┘
                     (Claude confirms bin)   (gripper monitored while moving)
```

1. **`park`**: arm over the bin, out of the stand camera's view of the start area.
2. **`look`**: stand camera finds the box. Claude checks the green outline is on the box. `found: false` or
   `reachable: false` → stop and ask the user.
3. **`hover`**: one smooth move to about 5 cm above the box, gripper open, wrist turned to the box angle.
4. **`wrist` + `align L R`**, repeated until `aligned: true` (at most 4 align calls).
   - Claude reads where the box's long edges cross the ruler drawn on the wrist photo.
   - `align` shifts the gripper across the box.
5. **`pick`**: descend and close.
   - `holding: false` → it already reopened and went back to hover; restart from `park` (up to 3 attempts in total).
6. **`carry`**: one smooth move into the bin, release, back to park.
   - It reads the gripper every 20 ms. If the box is not held 2 cm above the table, or drops later, it stops, opens and
     parks with `placed: false` and a `reason`; restart from `park`.
7. **`look`**: `found: false` and the box visible in the bin means success.

Claude looks at images in three places: the `look` outline, the wrist ruler (1–3 times), and the final `look`. Everything
else is decided in code.

Older step-by-step commands (`descend`, `grip open|close`, `lift`, `front`, `place`, `nudge`) still work. The procedure
no longer uses them.

### Timed autonomous demo

`demo` takes one immediate `look` when started. After each successful `carry` it does **not** take the old final `look`;
instead, with the arm at park, it checks at 3, 30 and 60 seconds after the placement. At any check a found, reachable box
runs `look → hover → wrist/automatic align → pick → carry` without voice prompts or operator pauses. A missing or
unreachable box, an uncertain wrist estimate, and an empty grasp return/stay at park and leave the later checks intact.
After the 60-second check without another successful placement it exits and needs a new human activation. A carry drop,
camera/serial fault, or Ctrl+C is terminal: the dropped object's position is unknown, so it must not start another motion.
The operator places a box only while the arm is parked and keeps hands out of the workspace before each check.

## 3. Files

| File | Role |
|---|---|
| `CLAUDE.md` | Claude's instructions: hard rules, command table, procedure, how to read the wrist ruler, background for judging images |
| `.claude/settings.json` | Which `./r` commands run without confirmation (only non-moving ones) |
| `r` | `exec <vendor LeRobot venv python> robot.py "$@"`. The venv path is hard-coded; the vendor driver lives there |
| `robot.py` | All commands, the `Arm` class (serial I/O, `move`, `follow`), the safety layer, state file, logging, voice prompts |
| `vision.py` | Stand-camera perception: ArUco detection, affine alignment to the reference frame, box segmentation |
| `grasp_map.py` | Box position and angle → hover and grasp joint angles, fitted from 20 hand-taught grasps; coverage check |
| `traj.py` | Smooth joint-space trajectories: polyline with Bézier-blended corners plus time scaling under velocity and acceleration limits |
| `teach.py` | Tool used once to record the 20 taught grasps (photo, hover pose, grasp pose per point) |
| `kinematics.py` | Forward kinematics from the vendor URDF. **Not used at runtime**: the fit was off by 1–4 cm and was dropped |
| `eval_agent.py` | Operator side of the 20-placement test: speaks each placement, waits for keys, writes `results.csv` |
| `compare_eval.py` | Per-placement table: ACT, π0.5, agent v1, agent v2 → `outputs/agent_eval/compare_fixed2.md` |
| `traj_compare.py` | Offline comparison of the old stop-and-go motion against `traj.py` on the 20 taught positions |
| `test_markerless.py` | Cached alignment, box finding without markers, and the marker-free camera-shift check |
| `calibration/stand_camera.json` | Cached stand-camera → reference affine, refreshed whenever ≥ 3 markers are seen |
| `calibration/stand_reference.jpg` | Background reference photo for the camera-shift check (`./r camref`) |
| `test_recover.py` | Fake-serial tests for `recover`, the stale-phase `park` path and the `demo` start-up order |
| `auto_demo.py` | Hardware-free scheduler for `demo`: immediate scan plus the 3/30/60-second windows; invokes only existing commands with `--quiet` |
| `wrist_vision.py` | Conservative OpenCV reader for the wrist ruler: blue-print projection, fixed box width and contrast gate; emits no measurement on uncertainty |
| `eval_wrist_edges.py` | Offline comparison of automatic wrist edges with historical human `align L R` records |
| `calibration/aruco_front.json` | Frozen marker reference (2026-11-17). The taught table's coordinates live in this frame |
| `calibration/teach_points.jsonl` | The 20 taught grasps: box centre and angle in the reference frame, hover and grasp joint vectors |
| `calibration/hover_bias.json` | Hover pre-correction model fitted by `fit_hover_bias.py` from logged align runs |
| `fit_hover_bias.py` | Refits `calibration/hover_bias.json` from `outputs/agent_runs/log.jsonl`; prints leave-one-out numbers |
| `calibration/wrist_align.json` | Wrist-align gain, about 5.4 from 20 manual-ruler measurements. Updated only by manual `align`; `align --strict` (the demo) never writes it |

Shared code outside `agent/`:
- `scripts/check_setup.py`: `CAMERAS` (device paths by id, resolution, fixed exposure) and `apply_exposure`.
- `scripts/voice.py`: Piper TTS prompts.
- `scripts/eval_trials.py`: `TRIALS2`, the 20 placements of set 2.
- The serial driver: `nexarm_teleop` from project 1 (`~/nexarm-teleop-latency`).

Runtime output (`outputs/`, not in git):
- `outputs/agent_runs/state.json`: target, offset, phase, `grip_cmd`, align history.
- `outputs/agent_runs/log.jsonl`: one line per command, with timestamp.
- `outputs/agent_runs/img/`: every saved photo.
- `outputs/agent_runs/log.jsonl`: also contains `demo_event` records (scan timing, automatic edges, soft failures and stop reason).
- `outputs/agent_eval/<name>/results.csv`: test results.

## 4. Perception (`vision.py`, `robot.py cmd_look`)

**Frames.** "Reference frame" means pixel coordinates of the 640×360 stand-camera reference image. Each frame is aligned to
it with an affine fit to the ArUco marker centres (IDs 1–3 from the frozen reference; ID 0's position was measured
separately). A camera knocked by a few pixels still lines up. All targets, the taught table and the coverage check use
reference-frame coordinates.

**Markers.**
- Detected on the full 1920×1080 frame (`marker_corners_full`), then scaled to 640×360.
- `look` takes up to 3 shots and keeps the one with the most markers. Marker 1, in front of the bin, is often missed when the
  arm is at park; 3 markers are enough. With no marker in the first shot it does not retake.

**Without markers** (2026-12-01). The owner removed the markers from the desk, and `look` stopped at "fewer than 3
markers" although the box itself was found. Over 5 days and 193 look images with markers, the marker alignment had
corrected only about 2 px (0.64 px spread over the last 15), so the camera had not moved.
- **Cached alignment.** Whenever ≥ 3 markers are seen, `look` (or `camref`) stores the image → reference affine in
  `calibration/stand_camera.json`. Without markers, `look` uses that cache (`align_source: cache`). `find_box` then uses
  the fixed search polygon and no longer blanks the old marker spots, since there is no paper. The cache was seeded from
  the last look image that had markers (12-01 00:12).
- **Marker-free camera check** (`vision.camera_shift`).
  - Compares the current frame with a background reference photo (`calibration/stand_reference.jpg`, saved by
    `./r camref` with the arm at park).
  - Uses ORB features (5000, at 960×540), ratio test 0.75 and a RANSAC similarity fit (2 px). The start area, scaled
    ×1.25, is masked out; the box, hands and the arm's shadow live there. Things that change elsewhere (boxes in the
    bin, a keyboard) are RANSAC outliers.
  - Reports `shift_px`: the largest displacement of the start-area corners, in 640×360 px. Above 4 px it is `moved`;
    under 30 inliers it is `unverified`.
  - Without markers, `look` refuses on `moved` or a missing reference and continues on `unverified`. With markers it only
    reports, since the markers already correct the shift.
  - Live: about 1500 inliers, 0.05–0.08 px on an untouched camera, about 25 ms per check.
  - Offline on saved frames: synthetic 3 px measured as 3.07, 12 px as 12.18 (alarm), 0.5° as 0.53°; 1° raised the alarm.
  - Tests are in `test_markerless.py`.
- **What it does not do.** It detects a moved camera but does not correct for it. After a bump, put the camera back (the
  check passes again), or put markers down, run `look` (refreshes the cache), then `./r camref`.

**Box segmentation** (`find_box`). Since 2026-12-01 it picks the candidate with the most blue print, not the largest
white blob. With a clear plastic bag and white paper added to the start area, the largest blob was the bag. It was
outside the taught area, so `look` reported the box unreachable twice. Candidates now need ≥ 100 blue pixels making up
≥ 10% of their area. On the archived look images genuine boxes had at least 534 blue pixels (43%), while the bag, paper
and marker paper had none.
- With markers, 148 of 154 detections were unchanged. The other six: 4 old fixes on marker paper are now rejected, 1
  moved from marker paper to the real box, and 2 partial-box fixes with little blue are now missed (`found: false`, retried
  at the next check).

**Box segmentation** (`find_box`):
- Mask = white (S < 60, V > 140) ∪ blue print (H 85–130, S ≥ 25, V ≥ 60) ∪ strong red (H ≤ 10 or ≥ 170, S ≥ 130, V ≥ 190),
  clipped to the start area (the marker quadrilateral scaled ×1.6).
- Each detected marker's paper is blanked at 2.5× the marker size. A missed marker is blanked with a paper-sized square at
  its reference position.
- After a close/open, the largest blob's minimum-area rectangle must have length 40–150 px, width 14–60 px and aspect
  1.8–7. Its centre and angle are mapped to the reference frame.
- The orange part of the end print is the same colour as the desk and is still missed, which shifts the centre up to about
  1 cm along the box.

**Size of the change.** The blue/red terms, the wider size limits and the 2.5 paper scale were added on 11-28 and are not
yet committed. On 49 saved look images they changed no earlier detection by more than 10 px, except one wrong old fix that
is now corrected. They found 5 boxes the old rule missed, including both v2 failures. On empty-table images the blue term
gave zero false pixels.

## 5. Grasp poses (`grasp_map.py`, `robot.py _target_poses`)

**Joints 1–3** (base, shoulder, elbow): a ridge-regularised quadratic in the box centre (x, y), separately for the hover and
grasp poses. Leave-one-out error: base median 24 counts (about 1 cm); elbow and wrist pitch median 33–38, worst 140–160 at
the area's edge.

**Joint 4** (wrist pitch) = j2 + j3 − constant, which keeps the gripper vertical. The constant's standard deviation over the
taught points is 30 counts.

**Joint 5** (wrist roll):
- Gripper yaw relative to the base is interpolated from the box angle, with a 180° period.
- Of the candidates j5 + k·2048, the one inside ±1030 of centre and closest to it is used. The follower's wrist is
  firmware-limited to about ±91°.
- The choice of k (the "branch") mirrors the wrist image. `align` accounts for it.

**Coverage.** Targets outside the taught points' bounding box (+10 px) are refused: "不在手教覆盖的范围里".

**Offset.** `state.json["offset"]` (reference px, set by `align`) is added to the box centre before the lookup. `hover`,
`pick`, `carry` and `lift` all use the shifted target.

## 6. Wrist alignment (`robot.py ruler`, `cmd_align`)

**The ruler.** The open fingers sit at fixed places in the wrist image. Their inner edges at row y = 330 are at x ≈ 204 and
498, measured from a dark-pixel frequency map over 31 photos, so the midline is at 351. `wrist` saves the raw photo plus a
copy with a ruler on row 330: a tick every 10 px, labels every 50, yellow dots at the finger edges, a cyan midline.

**What Claude does.** Claude reads the box's left and right long-edge crossings, L and R. An edge hidden under a finger is
read as that finger's dot.

**The `align` command.**
- e = (L + R)/2 − 351; gaps = L − 204 and 498 − R.
- Aligned if both gaps ≥ 35 (`GAP_OK`), whether or not the box is centred. The fingers are 294 px apart and the box is
  about 165–170 px wide on the ruler row, so this allows a centre offset of about ±29 px; the old rule allowed ±12
  (±7 in the demo).
  - On the 52 human-labelled wrist images, the automatic reader under this rule accepted 72% without a move (the old
    rule: 23%), and none had a real gap under 15. At 30 one dangerous case slipped through.
  - The margin also absorbs a box turned a few degrees, which changes the gap along the fingers.
- Otherwise it shifts the target by −e/g reference px along the box's short axis. That axis is the unit vector
  perpendicular to the box angle in the reference frame.
- Caps: 12 px per step (4 while the gain is uncalibrated), 20 px in total, 4 calls per box. The coverage check still
  applies. The cap was 8 until 2026-11-30: in the demo, 8 of 32 first readings were 44–54 wrist px off, more than one
  8 px step can correct at a gain of about 5.4.
- **Hover pre-correction** (2026-11-30). The first align offset turned out to be systematic, a function of the box
  centre. A likely cause: the taught grasps were recorded with the white-only detection, and blue and red now shift the
  measured centre.
  - `fit_hover_bias.py` pairs each logged `look` with its first `align` reading. It fits the correction the box needed,
    across the box in reference px, as a ridge-regularised linear function of (x, y), and writes
    `calibration/hover_bias.json`.
  - `look` applies the prediction to `offset`, clipped to ±6 px and dropped if it would leave the taught area, and
    reports it as `feedforward_ref`.
  - On the 34 demo-era cases, leave-one-out, the median initial offset falls from 3.3 to 1.5 reference px.
  - Replaying those cases in a simulation with ±4 px reading noise:

    | Change | Mean align calls | Aligned on the first call | `align_limit` |
    |---|---|---|---|
    | Before (polluted gain 10.05, 8 px cap) | 2.53 | 22% | 4.6% |
    | Gain 5.41 | 2.09 | 21% | 2.1% |
    | + 12 px cap | 2.03 | 22% | 1.6% |
    | + pre-correction | 1.80 | 40% | 1.3% |

    A second replay modelled the arm executing a variable fraction (±25%) of each commanded step, which was seen on
    the robot. With the old centre rule (±7 px), 16% of boxes needed a direction reversal; the mean was 1.90 calls and
    38% were aligned on the first call. With the gap rule (both gaps ≥ 35 px) and calibrated gain: 1.08 calls, 92%
    aligned on the first call, no reversals, no `align_limit`.

  - Refit after more runs with `fit_hover_bias.py`; it adds back the pre-correction each `look` applied.

**Gain g** (wrist px per reference px):
- Measured from consecutive calls on the same box: (e₂ − e₁)/step. Once a calibration exists the step always uses the
  calibrated gain, and the measured value is only reported (`measured_gain`) and, for manual readings, averaged into the
  file. A single measurement is too noisy to act on: on 2026-11-30 a first step moved only about half as far as
  expected, the measured gain was 3.0, and the next step overshot and had to be reversed. Only without a calibration
  (sign unknown) does a measured gain drive the next step, so that a wrong sign still corrects itself.
- Normalised for the wrist branch and averaged into `calibration/wrist_align.json` (about 5.4 over 20 measurements).
- Only manual `align` calls persist it. With `--strict` (automatic readings in `demo`) the measured gain is used for the
  current box only. On 2026-11-29, automatic misreadings had written values such as −6.96 and −20.35 and drifted the
  gain to about 10. The file was restored to the committed manual calibration on 2026-11-30; the polluted copy is not kept
  in the repo.
- Claude's readings are good to about ±5 px.

**Automatic demo reader.** The earlier full-frame white/blue/red segmentation was dropped: a washed-out desk, arm shadows
and shadowed print fooled it. `wrist_vision.py` instead uses only the blue print in a 41-pixel ruler band, searches the
known 165–181 px wrist width, and requires at least 0.02 blue contrast against both neighbouring table bands. It returns
no result rather than guessing.

**Row fallback** (2026-11-30, `detect_edges_robust`, used by `wrist`). The arm's shadow can fall exactly on the
ruler-row print, especially for a box turned at about 70°. Blue contrast there drops to about 0.06 and the fixed-width
window wanders until it hits a finger. On the robot that gave a reading about 40 px off; `align` made a full step from it
and lost the box.
- The reader now accepts the ruler row only with contrast ≥ 0.15 and a window that does not touch either finger.
  Otherwise it tries rows 290–410 and takes the one with the highest contrast (also ≥ 0.15).
- It converts that row's edges back to the ruler row, keeping each gap to the finger at that row, and reports `row`.
- On the 52 labelled images it read 49, with a median edge error of 4.5 px. It accepted 38 without a move, none of them
  with a real gap under 15. On the 173 archived wrist photos the ruler row was unusable in 38; another row rescued 32.

`demo` calls `align --strict`. Since 2026-11-30 that flag only stops automatic readings
from writing the gain calibration; acceptance is the gap rule in section 6. On the 52 archived human-labelled readings, the current reader returned 50 measurements
(96.2%); their median absolute edge error was 4 px and median centre error 3.5 px. This is an offline check, not a live
success-rate evaluation; retain the confidence gate and run the demo under supervision first.

## 7. Motion (`traj.py`, `robot.py Arm.follow`)

**Why joint space.** Paths are planned in joint space, so there is no inverse kinematics and no singularity issue. Cartesian
straight lines are not used because the kinematic model is off by 1–4 cm. The constraints that matter are joint limits and
not touching the table or the bin rim.

**Path.**
- Straight joint-space lines between the old, validated waypoints. Corners are replaced by quadratic Bézier blends of radius
  60 counts (capped at 40% of each neighbouring segment).
- This stays within about 12 counts of the old polyline. A PCHIP spline was tried first; it cut corners by 30–90 counts.

**Timing.** The fastest ṡ(s) is found under per-joint |q′ṡ| ≤ V and |q′s̈ + q″ṡ²| ≤ A, with a forward then a backward pass
and zero speed at both ends. `seg_scale` can slow chosen segments; since 2026-11-30 no demo motion uses it. Jerk is not
limited; measured
acceleration peaks are about 1.5× A at blend joins. Planning takes 30–80 ms.

**Limits** (`robot.py`).
- Every motion the demo uses runs at `VFAST` / `AFAST` through `fast_to()`, with no half-speed segments (owner's request
  on 2026-11-30: fixed scene, maximum speed that does not harm the servos). That covers `hover`, `pick` (gripper
  opening, retreat), `carry` (lift, transport, release, return), `recover` and `park`. At the owner's request
  two motions keep their original speeds: the `align` move (slow straight line, `VSLOW` 200 counts/s) and the `pick`
  descent to grasp height (`VSLOW` / `AMAX` 800).
  - `VFAST = [550, 600, 1000, 1000, 800, 1500]` counts/s: the 99th percentile of follower joint speeds in the 150
    teleoperated demos, with the box carried at these speeds. The servo's no-load speed is about 3000 counts/s.
  - `AFAST = 3000` counts/s² (2000 before 2026-11-30; the demos' 95th percentile is about 4500).
  - Offline medians on the 20 taught positions: hover 1.76 → 1.42 s, carry 2.57 → 1.93 s, against the earlier half-speed
    lift and descent at `AFAST` 2000.
- Legacy step-by-step commands (`descend`, `lift`, `place`, `grip open`, `nudge`) still use VMAX 400 / VSLOW 200 / AMAX
  800.

**`Arm.follow(q, monitor)`.**
- Streams rows at 50 Hz and reads the follower every cycle (about 5 ms), recording `max_lag` (command − reading, joints 1–5).
- Calls `monitor(i, reading)` if given; True means stop and hold.
- At the end it waits until within 20 counts of the endpoint (at most 0.6 s).
- Measured lag at full speed is 70–77 counts; it settles every time.

**Routes** (waypoints, joint vectors; `UP` ≈ 5 cm vertical in the start area, `raised(p) = p + 1.6·UP`):
- `hover` from park: [current, raised(hover), hover]. From hover or grasp height it first rises vertically.
- `pick`: [hover, grasp] at VSLOW, then the gripper closes in steps of 15 counts until the reading lags the command by 80,
  then squeezes 40 past contact.
- `carry`: [grasp, grasp + 0.4·UP (check point), raised(hover), `CARRY_MID`, `CARRY_PRE` + 0.3·UP, `RELEASE`], open, then
  `PARK`. `CARRY_*` and `RELEASE` are medians of the 150 demos; the wrist roll stays at its grasp value.
- **Speed-up measured** on the robot against the pre-speed-up v3: hover about 4.9 → 2.0–2.7 s, carry 3.7–4.2 → 2.5 s. Offline
  medians: hover 3.0 → 1.8 s, carry 4.2 → 2.6 s.

## 8. Safety layer and state

- **Joint limits.** Every target is clipped to `LIMITS` (the demos' 0.5–99.5% range, minus 50 counts; wrists within ±1030).
- **Phase.** `state.json["phase"]` ∈ park / hover / grasp gates the commands:
  - `pick` needs phase hover and the arm within 60 counts of the hover pose;
  - `carry` needs phase grasp and a stored `grip_cmd`;
  - `place` needs phase hover;
  - `align` needs phase hover.
- **Stale phase and `recover`.** `phase` can be wrong: after a power cycle the vendor firmware moves the arm to its
  power-on rest pose (folded, gripper low over the start area, about [2049, 1610, 1492, 1952] for joints 1–4) while the
  record still says park. Interpolating straight to `PARK` from there can sink the gripper onto the desk or box (seen on
  2026-11-26).
  - `classify_pose` therefore uses measured joints only:
    - **park**: within 100 counts of `PARK`;
    - **table**: within 150 counts on joints 1–4 of the rest pose, a taught hover or grasp pose, or the current target's;
    - **bin**: near `CARRY_MID`, `CARRY_PRE` or `RELEASE`;
    - otherwise unknown.
  - `recover` refuses unknown poses and a closed gripper. For table poses it first rises by `CLEAR`·`UP`,
    then goes to `PARK`; for bin poses it goes straight to `PARK`.
  - `park` uses the same logic whenever the record is not hover or grasp. `demo` calls `recover` before its first scan.
  - Tests are in `test_recover.py`, with a fake serial port.
- **Gripper.** `holding` = 1350 < reading < 2080 and command − reading > 15. An empty close reads 2096–2109; the wide face
  about 1800–1850; a narrow or skewed grasp about 2033–2045.
- **Squeeze across commands.** Each command starts with the target equal to the current reading. When a grip is held,
  `grip_cmd` from `state.json` is reused so the 40-count squeeze is not lost.
- **Carry monitor.** At and just after the check point, one not-holding reading aborts. Later, 3 consecutive ones abort.
  An abort opens the gripper, rises and parks. The wrist camera runs in a background thread during carry and saves a frame
  just after the check point and one at release, for audit only.
- **Voice.** Every moving command announces itself (Piper, Chinese) unless `--quiet` is given.
- **Ctrl+C.** During a move it holds the current position.

## 9. Evaluation and results

**Protocol.** Rules are fixed in advance and written in the roadmap.
- Set 2 of the placement table, 20 positions (`TRIALS2`), in order.
- A trial succeeds only if the box ends in the bin, nobody touched it and the agent never stopped to ask. Its own retries
  count.
- The operator scores each trial by key (`eval_agent.py`), which also times it.

| Version | What changed | Set 2 (strict) | Notes |
|---|---|---|---|
| v1 (11-26–28) | look → hover → wrist check (stop if a finger overlaps the box) → descend → grip → lift → front photo → place | 12/20 | 3 wrist-check stops, 1 refused, 4 environment/vision |
| v2 (11-28) | + wrist ruler and `align`; markers on the full frame with retakes | 18/20 | Both failures were stand-camera detection; median 97 s per trial (82 s from the look that found the box to the final look) |
| v3 (11-28, not yet scored) | + smooth `hover`, `pick`, `carry` with grip monitoring; fewer commands | try-outs 5/5 placed | 6–10 commands per trial instead of 11. Speed-up and blue/red detection added after the first 3 try-outs |
| timed demo (11-29, not yet scored) | + silent 3/30/60-second loop and conservative Python wrist reader | not yet run | Its archived-image result is not a placement result |
| v3 with distractors (12-01, scored) | `./r trial`: fully autonomous, no markers, 4 distractors moved every trial | **19/20** | All 19 on the first attempt; 26–39 s per trial (median 29 s, v2 97 s on the same measure). The failure: a box at the edge of the taught area, where align's correction would leave the coverage. 22/22 looks on the right box, camera check 22/22 ok. `results/agent_v3_trials.csv` |
| demo with distractors (12-01, not scored) | + markerless alignment and camera check, box picked by blue print, gap-based align, full-speed motion | try-out: 14/14 carries placed, 17/17 looks on the right box | No markers on the desk; two plush toys, a clear plastic bag and white paper moved around between boxes. 13–16 s per box (median 14.5); 10 of 14 aligned on the first photo. One soft failure (align target outside the taught area), recovered at the next check. Three runs, all ended by Ctrl+C. Not a fixed-placement evaluation |

For reference, ACT and π0.5 (RTC) scored 13/20 each on the same placements (11-22). They ran on a different day and were
not interleaved, so this is not a test.

**Files.**
- `results/agent_trials.csv` (v1) and `results/agent_v2_trials.csv` (v2): public, English.
- `outputs/agent_eval/agent_v{1,2}_fixed2/results.csv`: the originals, Chinese notes.

## 10. Known issues and next steps

- **v3 is unscored.** It has not yet been run on the 20 placements. Do that with frozen code and the same rules, and compare
  success and time with v2.
- **Uncommitted changes** (as of 11-28 23:50): `vision.py` (blue/red mask, size limits, paper scale), `robot.py` (`VFAST`/
  `AFAST`, lag measurement and settle wait, check-frame fix) and `calibration/wrist_align.json`. Commit before scoring.
- **Ruler reading is the main time cost.** Claude reads the ruler 1–3 times per trial. A detector trained on the saved
  `*_wrist_ruler.jpg` / `*_wrist.jpg` pairs could replace it. The timed demo currently uses a deliberately non-learning,
  contrast-gated reader; evaluate it on the robot before claiming a success rate.
- **Timed demo safety.** It assumes the operator only places a box while the arm is parked. It has no person detector;
  a carry drop, camera/serial fault, or Ctrl+C is terminal until the workspace is cleared and the task is started again.
- **Detection still misses** the orange end (same colour as the desk) and depends on fixed size limits.
- **Coverage.** Boxes outside the 20 taught points are refused. Accuracy is lowest at the area's edge.
- **Hardware:**
  - Power the arm off between sessions. After about 13 h holding torque, the shoulder sagged 77–94 counts and `pick`'s
    hover check refused.
  - The stand camera can drop off USB (error −71); re-plug it.
  - If a marker is knocked, compare its pixel position with earlier look images.
  - The wrist is limited to ±91° by the servo or co-processor firmware.
