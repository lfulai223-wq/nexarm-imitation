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
- Every moving command announces itself by voice; you do not need to add voice yourself.

## Commands

All print one line of JSON. Image paths are absolute; open them with the Read tool.

| Command | What it does | Check after |
|---|---|---|
| `./r state` | joint readings, `gripper_open` | — |
| `./r park` | arm goes over the bin, out of the camera's view of the start area | — |
| `./r look` | stand camera finds the box: `found`, `center_ref`, `angle_deg`, `reachable`, `image` | Read `image`: the green outline must be on the medicine box (white box with blue print), not on paper or the arm |
| `./r hover` | moves above the last box found by `look`, about 5 cm up, gripper open, wrist aligned | — |
| `./r wrist` | wrist camera photo | Read it: the box should be between the two black fingers, roughly centered, its long side running between the fingers |
| `./r descend` | from hover down to grasp height (refused if not at hover) | — |
| `./r grip close` | closes until it touches the box: `holding` | `holding` must be true |
| `./r grip open` | opens the gripper | — |
| `./r lift` | back up to hover height: `holding` | `holding` must still be true |
| `./r front` | stand camera photo | Read it: after lift, the box should be off the table, in the gripper |
| `./r place` | carries to the bin, opens, returns to park (refused unless at hover) | — |
| `./r nudge DX DY` | experimental, do not use unless the user asks | — |

## Procedure for "put the box in the bin"

1. `./r park` (always start here so the start area is visible).
2. `./r look`, then Read the image.
   - `found: false` → tell the user you cannot see the box and ask them to place it between the four markers. Stop.
   - `reachable: false` → ask the user to move the box toward the middle of the markers. Stop.
3. `./r hover`, then `./r wrist` and Read it. If the box is clearly not between the fingers (more than about a quarter of
   the image off center, or turned across the fingers), go to step 7 instead of grasping.
   - Also check both edges: between the inner edge of each black finger and the box's long edge on that side there must
     be visible table. If either finger overlaps the box edge, or the box edge touches the finger, do not descend: tell
     the user which side is too tight, ask them to move the box a little toward the middle and lay it straight, and stop.
     Retrying does not help here, because `hover` goes to the same spot for the same box position.
     Why: the box's wide face is almost as wide as the open gripper. On 2026-11-26 the box spanned about x 240–490
     with the right finger's inner edge near 490; on descent that finger landed on the box edge and flipped it onto its
     narrow side. The successful grasp that day spanned about x 265–470, with clear table on both sides.
4. `./r descend`, then `./r grip close`.
   - `holding: false` → `./r grip open`, then go to step 7.
5. `./r lift`, then `./r front` and Read it.
   - `holding: false`, or the box is still lying on the table → `./r grip open`, then go to step 7.
6. `./r place`, then `./r look`. `found: false` and the box visible in the bin in the image means success. Tell the user.
7. Retry: `./r park`, then start again from step 2. At most 2 retries (3 attempts in total). After the third failure,
   stop and tell the user what went wrong at each attempt.

At the end, report in one or two sentences: success or not, how many attempts, and where it failed if it did.

## Background (for judging images)

- The stand camera looks at the table from above the arm. Four black-and-white ArUco markers mark the start area; the
  purple outline in `look` images is the search area. The bin is the white tub at the top right.
- One end of the medicine box has an orange pattern the same color as the table, so the green outline often misses that
  end. That is expected and fine.
- Grasp poses come from 20 hand-taught examples (`agent/calibration/teach_points.jsonl`); boxes near the edge of the start
  area are less accurate than boxes near the middle.
