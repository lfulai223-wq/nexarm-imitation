# Robot agent: put the medicine box in the bin

You control a NexArm desktop robot arm through the `./r` command in this folder. The user gives an instruction such as
"把药盒放进收纳盒" and you carry it out by calling commands, looking at the images they save, and deciding the next step.
Reply to the user in Chinese, briefly.

## Hard rules

- Move the robot only with `./r <command>`. Never write or run other code that talks to the arm, never send joint angles,
  never edit `robot.py`, `grasp_map.py`, `vision.py` or this file during a task.
- Run one `./r` command at a time and read its JSON result before the next one.
- If a command prints `"ok": false`, or anything looks wrong in an image, stop and tell the user. Do not work around it.
- If the user says stop (停 / 别动 / stop), stop immediately and do nothing else.
- Every moving command announces itself by voice; you do not need to add voice yourself. `./r demo` is the one
  exception: it deliberately runs silently for the unattended visual demo.

## Commands

All print one line of JSON. Image paths are absolute; open them with the Read tool.

| Command | What it does | Check after |
|---|---|---|
| `./r state` | joint readings, `gripper_open` | — |
| `./r park` | arm goes over the bin, out of the camera's view of the start area. If the record says park but the measured arm is elsewhere (e.g. after a power cycle), it rises first; it refuses a pose it cannot recognise | — |
| `./r recover` | ignores the record, recognises the measured pose (power-on rest pose, taught hover/grasp poses, bin route), rises vertically if near the table, then goes to park. Refuses an unrecognised pose or a closed gripper | `ok` must be true |
| `./r look` | stand camera finds the box: `found`, `center_ref`, `angle_deg`, `reachable`, `image`. Works with or without the ArUco markers on the desk (`align_source`: `markers` or `cache`); without markers it refuses if `camera_check` says the camera moved | Read `image`: the green outline must be on the medicine box (white box with blue print), not on paper or the arm. `ok: false` about the camera → tell the user, stop |
| `./r camref` | saves the stand camera's background reference photo (no arm motion; arm must be at park). Only when the user asks, after the camera has been put back or re-aimed | — |
| `./r hover` | moves above the last box found by `look`, about 5 cm up, gripper open, wrist aligned | — |
| `./r wrist` | wrist camera photo; `image` has a ruler drawn on it, `raw` is the plain photo | Read `image`: see "Reading the wrist ruler" below |
| `./r align L R` | `L`, `R` are the box's left and right edges read on the ruler. If both fingers have at least 35 px of table to the box edge, it reports `aligned: true` without moving (the box need not be exactly centred); otherwise it moves the gripper toward centring the box | `aligned: true` means no move was needed; after a move, run `./r wrist` again and read again |
| `./r pick` | from hover down to grasp height and close: `holding`. If not holding it opens and goes back up to hover | `holding` must be true |
| `./r carry` | with the box held, one smooth move into the bin, release, back to park. Watches the gripper reading on the way: if the box is not held 2 cm above the table or drops later, it stops, opens and parks: `placed: false`, `reason` | `placed` must be true |
| `./r descend` | from hover down to grasp height (refused if not at hover) | — |
| `./r grip close` | closes until it touches the box: `holding` | `holding` must be true |
| `./r grip open` | opens the gripper | — |
| `./r lift` | back up to hover height: `holding` | `holding` must still be true |
| `./r front` | stand camera photo | Read it: after lift, the box should be off the table, in the gripper |
| `./r place` | carries to the bin, opens, returns to park (refused unless at hover) | — |
| `./r nudge DX DY` | experimental, do not use unless the user asks | — |
| `./r demo` | silent autonomous demo: immediately checks once, then after each placed box checks at 3, 30 and 60 seconds; it uses Python wrist alignment and calls the existing safe commands | Start only when asked explicitly; see below |

## Timed autonomous demo

Run `./r demo` only when the user explicitly asks for the autonomous demonstration and confirms the workspace is clear.
It first runs `recover` (from the power-on rest pose or any recognised pose it rises and goes to park) and refuses to start
if that fails or the gripper is not open. It makes one
immediate `look`; after every successful `carry` it stays at park and checks at 3, 30 and 60 seconds. A found, reachable
box runs `look → hover → wrist/automatic align → pick → carry` with no spoken prompt and no final confirmation photo.

The operator may place one box only while the arm is parked, then must move their hands clear before the next check.
`demo` stops after a 3/30/60 window with no successful new placement. A missed detection, unreachable box, low-confidence
wrist reading, or empty grasp returns to park and waits for the next check. A carry drop, camera/serial error, or Ctrl+C
stops immediately and requires a person to clear the workspace before a new `./r demo`.

## Procedure for "put the box in the bin"

1. `./r park` (always start here so the start area is visible).
2. `./r look`, then Read the image.
   - `found: false` → tell the user you cannot see the box and ask them to place it between the four markers. Stop.
   - `reachable: false` → ask the user to move the box toward the middle of the markers. Stop.
3. `./r hover`, then `./r wrist` and Read `image`.
   - If the box does not reach the yellow ruler line (it lies above or below it), or it is turned across the fingers,
     go to step 7 instead of grasping.
   - Otherwise read where the box's left and right long edges cross the yellow line (see below) and run
     `./r align L R`. If it says `aligned: true`, go to step 4. If it moved, run `./r wrist` again, read the new edges and
     run `./r align L R` again. At most 4 align calls per box.
   - If `align` prints `ok: false` (box too wide, too many calls, would move too far), or after the last align the table
     is still not visible between each finger and the box edge, do not descend: tell the user what you saw and stop.
     Why: the box's wide face is almost as wide as the open gripper. On 2026-11-26 the box spanned about x 240–490
     with the right finger's inner edge near 490; on descent that finger landed on the box edge and flipped it onto its
     narrow side. In the 20-placement test (Nov 26–28) three boxes were off-centre like this; before `align` existed the
     agent could only stop.
4. `./r pick`.
   - `holding: false` → it is already back at hover with the gripper open; go to step 7.
5. `./r carry`.
   - `placed: false` → it has already opened and parked; tell the user the `reason` in one line and go to step 7.
6. `./r look`. `found: false` and the box visible in the bin in the image means success. Tell the user.
7. Retry: `./r park`, then start again from step 2. At most 2 retries (3 attempts in total). After the third failure,
   stop and tell the user what went wrong at each attempt.

At the end, report in one or two sentences: success or not, how many attempts, and where it failed if it did.

(The older step-by-step commands `descend`, `grip close`, `lift`, `front`, `place` still work, but the procedure no longer uses
them: `carry` checks the grip from the gripper reading while moving, so there is no separate lift-and-photo check.)

## Reading the wrist ruler

The yellow horizontal line is the ruler, with a tick every 10 px and a number every 50 px. The two yellow dots on it are
the inner edges of the open fingers (x ≈ 204 and 498), and the short cyan vertical line is the middle between them
(x ≈ 351), where the box's centre should be.

- Read where the box's left long edge and right long edge cross the yellow line, to the nearest 10 px. The edge is
  where the box (white border, blue print, or the red end) meets the table or a shadow. Use the white border, not the
  printed blue area inside it.
- If an edge is hidden under a finger, read the finger's dot position for that edge (the box is then at least that far
  out); `align` will move it.
- If you cannot tell where an edge is (image too dark, box blurred), do not guess: stop and tell the user.
- Report the two numbers you read in your reply, so the user can check them against the image.

## Background (for judging images)

- The stand camera looks at the table from above the arm. The purple outline in `look` images is the search area (it was
  defined by four ArUco markers, which may or may not still be on the desk). The bin is the white tub at the top right.
- One end of the medicine box has an orange pattern the same color as the table, so the green outline often misses that
  end. That is expected and fine.
- Grasp poses come from 20 hand-taught examples (`agent/calibration/teach_points.jsonl`); boxes near the edge of the start
  area are less accurate than boxes near the middle.
