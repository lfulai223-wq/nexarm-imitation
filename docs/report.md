# ACT and π0.5 on a desktop arm: report

The question: on one real task with one set of demonstrations, what does moving
from a small policy trained only on those demonstrations (ACT) to a large
pretrained vision-language-action model (π0.5) buy, and what does it cost?

**Short answer.** Across 40 fixed placements in two sessions, π0.5 with
real-time chunking (RTC) put the box in the bin 29 times and ACT 24 times, both
trained on the same 102 demonstrations. That difference is not statistically
significant (p = 0.27). On the first 20 placements π0.5 led (16 to 11 with RTC,
17 to 11 synchronously), mostly on one orientation of the box; on 20 new
placements, run interleaved, they tied at 13. The two fail differently: ACT
mostly at the grasp, π0.5 mostly after lifting the box by one end. π0.5 takes
245 ms to predict an action chunk against ACT's 9 ms. Run synchronously that
stalls the arm every 2 s; with RTC the stalls go away and successful trials
finish as quickly as ACT's. On 15 random flat placements π0.5 succeeded 12
times, all within the range the demonstrations cover. It failed all three
trials with distractor objects or a standing box. In a robustness session
(section 9), a printed card beside the box cost both policies three of eight
placements, and an extra lamp cost π0.5 three and ACT one; π0.5 did not prove
more robust. Four successes in which the operator had put a dropped box back
during the run are scored as failures (section 8).

Three later experiments (sections 11–13):
- **A third batch of demonstrations.** 48 more demos aimed at π0.5's grasp,
  with π0.5 retrained on all 150, did not help: 10/20 against the old model's
  14/20 within 25 s (p = 0.34). It still closed the gripper while moving.
- **A wrist limit.** Part of the failures trace to the follower's wrist,
  which a firmware or servo setting stops at ±91°.
- **A scripted pick-and-place.** Claude Code orchestrates it and the grasp
  poses are taught by hand, with no learned policy. It scored 12/20 on the
  second placement set. Every success came on the first try, and all eight
  failures came before the grasp. After adding a wrist-camera re-centring
  step and more robust marker detection, it scored 18/20 on the same
  placements, under the same rules.

The day-by-day log, in Chinese and including dead ends, is
[roadmap.md](roadmap.md). Every scored trial is in
[../results/trials.csv](../results/trials.csv).

## 1. Task and setup

- **Task.** Pick up a medicine box (an ointment carton, about 14–15 cm long)
  from a start area on the desk and drop it into a bin. The start area is about
  15 × 15 cm, 15–30 cm from the arm's base. The box always lies printed side up
  and is gripped across its middle. The task string given to π0.5 is
  `Pick up the medicine box and put it in the bin.` It uses different words for
  the two boxes so the language model does not confuse them.
- **Arm.** NexArm leader and follower: 5 joints plus a gripper, bus servos,
  4096 counts per revolution. Driven by the vendor's fork of LeRobot (0.5.2).
  The stock SO-101 driver stops at the servo model check (shown in project 1).
- **Cameras.** A stand camera at 640×360 MJPG (640×480 crops about 12% off
  each side) and a wrist camera at 640×480 YUYV, its only mode. On auto
  exposure the wrist camera ran at 11 frames/s and washed out the white box
  (14.5% of white pixels clipped). Fixed exposure (25 ms plus a brightness
  offset) gives 22.8 frames/s with nothing clipped, so both cameras run on
  fixed exposure with the curtains drawn and the ceiling light on.
- **Rate.** Recording, teleoperation during recording, and policy control all
  run at 15 Hz. Sampling the latest frame at 20 Hz, the stand camera gave a new
  frame only 82% of the time; at 15 Hz, every time.
- **Fixed scene.** From the first real demonstration to the last evaluation,
  cameras, arm base, bin, markers, lighting, camera settings and the box itself
  stay unchanged. Four ArUco markers (4×4, 50 mm) around the start area are
  only used to detect a moved camera: [scripts/check_setup.py](../scripts/check_setup.py)
  compares their pixel positions with a stored reference before each session.
  It also checks devices, frame rates, image brightness against the reference,
  follower servo readings and the leader–follower pose difference.

## 2. Data

| | Recorded | Kept | Notes |
|---|---|---|---|
| Batch 1 (Nov 15) | 50 | 45 | 4 skipped resets (operator in frame, or the arm never moved), 1 ended before the release |
| Batch 2 (Nov 17) | 59 | 57 | 1 ended before the release, 1 started with the box already gripped |
| Total | 109 | 102 | 26,139 frames, 29.0 minutes |

- The first attempt at batch 1 was abandoned after 7 episodes. The wrist camera
  dropped off USB mid-episode, the recorder exited, and the vendor code turned
  the torque off, which drops an arm that is mid-motion. After reconnecting, a marker and the bin had
  moved slightly. All configs now keep the torque on when the program exits,
  and the wrist cable runs along the arm with slack at each joint.
- Batch 2 was planned from the first evaluation (section 3): two rounds of
  horizontal placements (the second rotated 5–15°), one round each of the
  other orientations, and extra episodes at the positions batch 1 had covered
  least. The final set has about 26 horizontal, 22 vertical, 21 diagonal and
  21 mirrored-diagonal demonstrations, plus 10 free placements.
- Reading a placement table at the robot led to two misplaced episodes, so
  [scripts/record_prompter.py](../scripts/record_prompter.py) follows the
  recorder's log and announces each placement by voice. The remaining 51
  episodes took 30 minutes with no misplacement.
- Every episode was checked from the joint data and its first frame, and
  questionable ones from the video.

## 3. ACT

**Configuration.** LeRobot's ACT: 52 M parameters, an ImageNet-pretrained
ResNet18 image encoder and a transformer that predicts a chunk of actions at
once. The chunk is 30 steps rather than the default 100. 100 steps is about
2 s at 50 Hz but would be 6.7 s of open-loop motion at 15 Hz; 30 steps is 2 s
again. Trained for 100,000 steps at batch 8, bf16, seed 1000: 3 h 27 min on an
RTX 5060 Ti 16 GB. Each 30-step chunk is executed in full before the next
prediction, as in training. One prediction takes 9 ms.

The training loss (L1 plus 10 × KL) said little: with 45 demos it bottomed at
0.110 at 35,000 steps and ended at 0.118. The real arm decided.

**First evaluation: 45 demos, 6/20.** 25 s per trial, 20 fixed placements
(section 5). All 14 failures stopped at the grasp: in none was the box carried
over the bin with the gripper closed. 3 never closed the gripper, and 11 closed
it 1–4 times without lifting the box. The successes grasped the box at 5–10 s
and released it over the bin 3–4 s later. So once ACT held the box, carrying
and releasing were not a problem. Horizontal placements went 0/7.
Batch 1 had about 4 horizontal demonstrations, against about 11 vertical and
20 diagonal.

**Inference variants (same model, two trials each, both horizontal).**
Temporal ensembling (predict every step, average the overlapping chunks) made
the arm slower and hesitant: median joint speed 105–128 counts/s against
180–375. One trial closed the gripper only at 18 s, the other never.
Re-planning every 10 steps never closed the gripper in 40 s. A possible reason
is that the close comes late in the chunk, so each new prediction starts the
approach again; this was not verified. Executing full chunks with 40 s per
trial closed the gripper 5 and 8 times without lifting. Two trials per variant
prove nothing on their own; they were stopped because the motion looked
clearly worse. With horizontal placements at 0/13 across all settings, the
answer was more data, not a different inference mode.

**45 against 102 demos (Nov 17).** The two models were interleaved: each
placement was run twice in a row, once per model, alternating which went
first. The voice prompts said only "round one" and "round two", not which
model was running.

| | 45 demos | 102 demos |
|---|---|---|
| In the bin within 25 s (joint data) | 6/20 | 11/20 |
| In the bin within 40 s (operator) | 8/20 | 12/20 |
| Median release time, successes | 17.7 s | 11.1 s |
| Horizontal / vertical / diagonal / mirrored | 0/7, 5/7, 2/5, 1/1 | 4/7, 5/7, 2/5, 1/1 |

Placement by placement: within 25 s, 5 placements succeeded only with 102 demos
and none only with 45 (exact sign test, p = 0.06); within 40 s, 5 against 1
(p = 0.22). The gain is entirely horizontal, where batch 2 added data. The
45-demo model scored 6/20 within 25 s again, as on the first day, so the setup
was stable across days. The 102-demo model went forward to the comparison with
π0.5.

## 4. π0.5

**What fits on 16 GB.** π0.5 (`lerobot/pi05_base`) has 4.1 billion parameters.
[scripts/pi05_train_memory.py](../scripts/pi05_train_memory.py) runs one
training step exactly as `lerobot-train` does (forward, backward, gradient
clipping, AdamW, gradient checkpointing) on synthetic inputs shaped like this
dataset:

| Fine-tuning | Trainable parameters | Peak memory at batch 8 | Largest batch | Time per sample |
|---|---|---|---|---|
| Everything | 4.14 B | — | out of memory at batch 1 | — |
| Vision encoder frozen | 3.73 B | — | out of memory at batch 1 | — |
| Action expert only | 0.69 B | 13.3 GB | 8 | 0.41 s |
| LoRA, LeRobot default targets | 1.3 M | 10.7 GB | 16 | 0.40 s |
| LoRA r=16 on all linear layers of both models | 26.6 M | 11.5 GB | 16 | 0.61 s |

Time per sample hardly depends on batch size (the GPU is saturated), so
training time depends only on the number of samples seen.

**Recipe.** LoRA rank 16 on the attention and MLP projections of both the
language model and the action expert. The action input/output projections and
the time MLP are fully trained, as in OpenPI's low-memory LoRA configuration.
The vision encoder is frozen; OpenPI trains it, but its gradients and
optimiser state (about 5 GB) do not fit. 28.7 M trainable parameters (0.69%).
Learning rate 2.5e-4 (ten times π0.5's default, as LeRobot's PEFT guide
suggests for LoRA) with cosine decay to 2.5e-5 after 400 warm-up steps; other
settings at π0.5 defaults. Action chunk 50. 12,000 steps at batch 8, about
3.7 passes over the data: 14 h 47 min, 4.4 s per step, 13.3 GB peak. The loss
(flow-matching MSE) fell from 2.04 to 0.065 and was still falling.

Two obstacles on the way:

- The tokenizer comes from `google/paligemma-3b-pt-224`, which is gated
  behind the Gemma licence. It needed a Hugging Face login after accepting
  the licence.
- The processor config of `lerobot/pi05_base` on the Hub names one step
  `relative_actions_processor`, while the vendor's LeRobot registers the same
  class as `delta_actions_processor`. [scripts/train_pi05.py](../scripts/train_pi05.py)
  registers the alias and otherwise is `lerobot-train`. The step is disabled
  here, so it does nothing either way.

`torch.compile` ran out of memory on the first step in both modes tried.

**Offline check before the real arm.** On 40 frames spread over the dataset,
predicting 30 steps as deployment would, mean error against the recorded
actions in counts per joint:

| | First step, median | Mean over 30 steps, median | Worst frame |
|---|---|---|---|
| ACT, 102 demos | 7, 4, 10, 10, 9, 1 | 11, 11, 15, 17, 17, 2 | 61 |
| π0.5 | 15, 14, 33, 37, 55, 11 | 20, 34, 55, 55, 68, 17 | 287 |

π0.5 fits the training frames less tightly. ACT saw each frame about 30 times
against π0.5's 3.7, and π0.5 samples its actions from noise. Still, the errors
are of the right magnitude (a normalisation bug shows up as hundreds or
thousands of counts), and on the real arm π0.5 did better.

**Deployment.** Prediction time at batch 1, with pre- and post-processing:

| | Step that predicts a new chunk | Other steps (from the queue) |
|---|---|---|
| ACT, 102 demos | 9 ms | 1.1 ms |
| π0.5, LoRA unmerged (LeRobot default) | 373 ms | 6.9 ms |
| π0.5, LoRA merged into the weights | 245 ms | 2.8 ms |

Merging takes 0.1 s, and the merged model's chunks differ from the unmerged
ones by at most 0.0074 in normalised units (about one count). The bare model
without LoRA or pre-processing predicts a 50-step chunk in 246 ms with 10
denoising steps, using 8.8 GB. Loading took 80 s, of which 73 s went into randomly initialising
4 billion parameters that the checkpoint then overwrites. Skipping that
initialisation brings loading to 12 s with identical weights (all 813 tensors
equal, identical chunks for the same noise). Both changes live in
[scripts/rollout_safe.py](../scripts/rollout_safe.py).

## 5. Evaluation protocol

- **Placements.** Set 1, used from the first day: five positions (four
  corners of the start area and the centre) × horizontal, vertical and
  diagonal (15), plus centre-left and centre-right × horizontal and vertical
  (4), plus the centre with the diagonal mirrored (1). Set 2 (section 8): 20
  other positions with the same orientation mix. Orientations are as seen in
  the stand camera.
- **Trial.** [scripts/eval_trials.py](../scripts/eval_trials.py) runs each
  trial as its own `lerobot-rollout` with recording, in its own directory, so
  an abort loses one trial at most. A voice prompt announces the placement.
  The operator places the box and starts the trial with a key, then scores it
  after the follower returns to its start pose. Keys pressed during the trial
  are ignored. A trial that crashes is logged as an error and re-run, and a
  trial with a setup mistake can be marked for redo. 25 s per trial on the
  first day, 40 s afterwards.
- **Success.** The box ends up in the bin without help. The bin's walls hide
  its inside from the stand camera, so the operator judges, and the videos are
  kept for review. A trial in which someone touched the box while the arm was
  running counts as a failure; this rule was made after a video review on
  Nov 22 (section 8), and it changed four scores.
- **Joint-data check.** The gripper counts as closed when its reading exceeds
  its opening value (the minimum over the first five frames) by 250 counts. A
  close-to-open transition with the base joint at 1509–1692 counts as a release
  over the bin; that range is the training demos' release range widened by 50.
  This gives a release time for every trial and a score at any cut-off, such as
  25 s within a 40 s trial. It agreed with the operator's own calls on all 160
  fixed-placement trials. Releases after a hand entered the frame are not
  counted. Times come from per-frame timestamps, because
  a control step that overruns records no frame: a 40 s π0.5 trial with
  synchronous inference has about 536 frames, and counting frames would make
  it look up to 4 s faster.
- **Comparisons.** Each placement pairs the two policies, and only placements
  where exactly one succeeded say anything, so the test is an exact sign test
  on those (McNemar's exact test). For ACT against π0.5 with RTC, the two
  placement sets were pooled into 40 pairs, as planned before set 2 was run.
  [scripts/eval_stages.py](../scripts/eval_stages.py) prints stages per trial
  and the paired test.

## 6. ACT against π0.5, placement set 1 (Nov 18)

π0.5 with synchronous inference (re-planning every 30 steps, ACT's rhythm)
ran first, then ACT, then π0.5 with RTC: three consecutive blocks of 20 in one
session at the same camera position, 10:19–11:54. This is not interleaved, and
it cannot be blind, because synchronous π0.5 visibly stalls.

| | ACT, 102 demos | π0.5, synchronous | π0.5, RTC |
|---|---|---|---|
| In the bin within 40 s (operator, corrected) | 11/20 | 17/20 | 16/20 |
| Within 25 s (joint data) | 9/20 | 15/20 | 13/20 |
| Horizontal / vertical / diagonal / mirrored | 2/7, 6/7, 2/5, 1/1 | 7/7, 6/7, 3/5, 1/1 | 4/7, 7/7, 4/5, 1/1 |
| Median release time, successes (range) | 9.9 s (8.5–36.9) | 15.3 s (4.5–29.4) | 9.7 s (7.3–33.1) |
| Control rate; frame gaps over 150 ms per trial | 14.9 Hz; about 1 | 13.4 Hz; about 18 | 15.0 Hz; none (max 131 ms) |

- **Paired.** Synchronous π0.5 against ACT: 7 placements to 1 within 40 s
  (p = 0.07), 8 to 2 within 25 s (p = 0.11). RTC against ACT: 6 to 1
  (p = 0.12), 4 to 0 within 25 s (p = 0.12). RTC against synchronous: 2 to 3
  (p = 1.00). As the operator scored them at the time, before the four
  corrections in section 8, ACT had 12/20 and RTC 17/20 (5 to 0, p = 0.06).
- **Where.** Most of the difference is the horizontal placements, the
  orientation ACT had struggled with since the first evaluation. Synchronous
  π0.5's three failures were one grasp in the wrong place, one pushed box and
  one drop after lifting. With RTC, all four failures had the box by one end,
  and three of them lifted it and dropped it. One placement (top-right,
  diagonal) failed under all three.
- **ACT across days.** ACT with 102 demos scored 12/20 on Nov 17 and 11/20 on
  Nov 18 (paired p = 1.00), although the camera had been re-aligned in between
  and the per-orientation split moved by a trial or two.
- **Synchronous π0.5 is slower to finish.** The arm stops for about 0.3 s each
  time a chunk is predicted, about 18 times per trial. Part of the slower
  completion is these stalls and part is slower motion.

## 7. Real-time chunking

LeRobot's RTC (`--inference.type=rtc`) predicts the next chunk in a background
thread while the control loop keeps executing every 67 ms. The first actions
of the new chunk are guided towards the not-yet-executed remainder of the
current one, like inpainting, so consecutive chunks join smoothly. It needs a
flow-matching policy, so it works for π0.5 but not ACT.

**Settings.** The next chunk is requested when 20 actions remain in the queue.
With 50-step chunks, a new image is used about every 30 steps (about 21
predictions per 40 s), the same rhythm as synchronous π0.5 and ACT. Execution
horizon 10, maximum guidance weight 10, exponential schedule: the values
LeRobot's RTC guide suggests.

**Offline check** at four points in the dataset, predicting the next chunk
after 20 executed steps with an assumed delay of 5 steps:

| | Gap between the new chunk's first 5 actions and the old chunk's remainder (counts, mean over the 5 actions, worst joint) | Time |
|---|---|---|
| No guidance (what synchronous inference does at every switch) | 95–344 | 254–257 ms |
| RTC guidance | 1–8 | 261–264 ms |

In this LeRobot version the guidance term is computed after the velocity, so
it does not backpropagate through the network as in the RTC paper; that is
why it costs only about 8 ms.

**Result.** 16/20 against 17/20 for synchronous inference (p = 1.00), with no
stalls (13.4 → 15.0 Hz). Successes were quicker than synchronous ones and as
quick as ACT's: median release 9.7 s, against 15.3 s synchronous and 9.9 s for
ACT. Three successes came after 25 s (two for synchronous), so the 25 s count
is two lower. The prediction itself still takes
245 ms; RTC moves it off the control loop.

**A serial bug RTC exposed.** 3 of the first 11 RTC runs exited with
`SerialTimeoutException: Write timeout` within the first second, before any
motion. Those trials were logged as errors and re-run. The vendor driver sets
a 50 ms write timeout, and pyserial checks it after writing a few bytes. While
the background thread runs inference it holds Python's GIL, so by the time the
main thread gets it back, 50 ms may have passed: the write itself had
succeeded. Synchronous inference runs in the same thread as the serial I/O,
which is why the 60 earlier synchronous runs never hit it. A model warm-up before
connecting helped but did not cure it; raising the write timeout to 0.5 s did.
Across the session, 4 of 24 runs errored, all at start-up, and none in the 22
runs since the change, nor in the 40 runs of Nov 22.

**Two quirks of the vendor's RTC, left as they are.** The inference delay is
computed as ceil(duration / 67 ms), which rounds 4 executed steps up to 5, so
one action is skipped at every chunk switch (the log warns each time). The
first chunk arrives while the queue is empty and the arm still, so its first
few actions are skipped too; the first command differs from the current pose
by up to 61 counts (45 for synchronous π0.5, 30 for ACT). No visible jolt.

## 8. Second placement set, interventions and failure review (Nov 20–22)

**Why a second set.** The set-1 comparison had two weaknesses: π0.5 and ACT
ran in blocks rather than interleaved, and the same 20 placements had been in
use since the first day. Before retraining anything, the same two checkpoints
were run on new placements.

**Design, fixed before the session.** 20 placements not used before: the
midpoints of the start area's four edges and the points halfway between the
centre and each corner, with set 1's orientation mix (7 horizontal,
7 vertical, 5 diagonal, 1 mirrored), the order shuffled once and frozen. ACT
synchronous and π0.5 with RTC took turns on each placement, alternating which
went first; the voice prompt does not name the model, but π0.5 loads about
12 s longer. Primary measure: release over the bin within 25 s from the joint
data, paired sign test; secondary: the operator's call within 40 s; then
pooling with set 1's ACT and RTC blocks. The design and analysis were
committed to the log before the run.

**Session.** 2026-11-22, 01:09–02:30. The ArUco offsets matched Nov 18 within
0.2 px, so the camera was where it had been for set 1. All 40 runs were valid
and none was redone. π0.5 with RTC had no control-loop overruns and no run
had a serial error.

| | ACT, 102 demos | π0.5, RTC |
|---|---|---|
| In the bin within 40 s (operator, corrected) | 13/20 | 13/20 |
| Within 25 s (joint data) | 11/20 | 11/20 |
| Horizontal / vertical / diagonal / mirrored | 3/7, 6/7, 4/5, 0/1 | 3/7, 7/7, 3/5, 0/1 |
| Median release time, successes (range) | 12.0 s (8.2–39.1) | 13.0 s (3.3–36.6) |

- **Paired.** 3 placements to 3 within 40 s and 4 to 4 within 25 s
  (p = 1.00 for both). Both failed on four placements, three of them
  horizontal.
- **Pooled with set 1** (40 pairs; set 1 back to back, set 2 interleaved):
  RTC 29/40, ACT 24/40, 9 placements to 4 within 40 s (p = 0.27); within
  25 s 24 against 20, 8 to 4 (p = 0.39). Compared with set 1, RTC went from
  16 to 13 and ACT from 11 to 13. Whether the change comes from the
  placements, from interleaving or from chance, 20 pairs cannot separate.
- The bottom-edge midpoint lies right under the gripper at the start pose:
  π0.5 closed without moving and released over the bin at 3.3 s.

**Operator interventions.** Labelling the set-2 failures turned up the
operator's hand in the stand camera during several π0.5 runs, putting a
dropped box back under the gripper. Every trial of every session was then
scanned for change along the left and bottom frame edges, the operator's side,
against the trial's first frames ([scripts/find_hands.py](../scripts/find_hands.py)),
and the flagged frames were looked at. The
operator's hand appeared during 13 runs
([results/operator_interventions.csv](../results/operator_interventions.csv)):
10 π0.5, 3 ACT, none before Nov 18. In four of them the policy succeeded
after the hand: ACT trial 13 and RTC trial 5 on set 1, ACT trial 6 and RTC
trial 3 on set 2. These are now failures, and the joint-data check ignores
releases after the hand. The corrections take set 1 from 12/17 to 11/16
(ACT/RTC) and set 2 from 14/14 to 13/13; before them the pooled comparison was
7 to 2 (p = 0.18), so the conclusion does not change. The evaluation tool now
says "hands off" as each run starts. The scan only sees hands that cross the
frame edges.

**Failure review.** Every failure, 70 across all sessions, was labelled from
frame sheets ([scripts/failure_review.py](../scripts/failure_review.py)): the
stand camera at the start and at the first gripper close, the wrist camera
just before and 0.67 s after the close, and frame strips from −1 to +3 s
where those were not enough. One reviewer, one main cause per failure, a
confidence for each ([results/failure_labels.csv](../results/failure_labels.csv)).
For the two policies compared on both sets:

| Main cause | ACT, 102 demos (60 trials) | π0.5, RTC (40 trials) |
|---|---|---|
| Closed far from the box | 5 | 0 |
| Over the box but off-centre | 6 | 1 |
| Orientation wrong | 3 | 2 |
| Centred and aligned, box not lifted | 6 | 1 |
| Lost after lifting (dropped, released on the rim) | 4 | 7 |
| Total failures | 24 | 11 |

- **ACT fails at the grasp, π0.5 after it.** 20 of ACT's 24 failures happen
  before the box leaves the table. 7 of π0.5's 11 happen after lifting, and in
  7 of the 11 it had grasped the box by one end.
- **The extra demos fixed the wrist.** At the first close on horizontal
  placements, ACT with 45 demos had the wrist 27–76° off in 8 of 12 failures.
  With 102 demos, after about 22 more horizontal demos, every close was within
  18°. Successful grasps had a median of 7°.
- **Grip firmness shows in the joint data.** When the gripper closes on the box,
  its reading stops at the box's width while the command keeps closing. That
  gap was at least 10 counts after the first close in 72 of 87 grasps that
  carried the box straight to the bin, and in none of the 57 failures where
  the gripper closed. It marks a firm grip, not success: 15 successes had less.
- **π0.5 closes while still moving.** Joint speed over the last second before
  the first close (absolute change summed over five joints, per second of
  recorded time): the demonstrations' median is 51 counts/s, ACT's 77 in
  successes and 49 in failures, π0.5's about 360 in both synchronous (359) and
  RTC (361) runs. The demonstrations slow to almost a stop before closing; ACT
  imitates that and π0.5 does not. In π0.5's failures the first close is also
  commanded only partway (median 1580, against 1760 in its successes and 1729
  in the demonstrations).
- **Wrong-place grasps cluster on one side.** On set 1, 13 of 18 grasps that
  closed far from the box were on the right side, which is 40% of the trials
  and sits along the stand camera's bottom edge.
- **Placements drift between days.** Side by side, first frames of the same
  nominal placement on different days differ visibly, most on the top-right
  ones. Pairs within a session were placed back to back and are comparable;
  comparing one placement across days is not.

## 9. Robustness: a card beside the box, and an extra lamp (Nov 22)

**Design, fixed before the session.** Eight of the set-2 placements that both
policies had solved that morning (four vertical, two horizontal, two
diagonal), each run three times in one session: unchanged, with a flat printed
coupon card about 3 cm from the box's long side on the operator's side, and with
an extra lamp shining on the start area from the side while the ceiling light
stayed on. The cameras kept their fixed exposure, so the lamp brightened the
images: the stand camera by 16% and the wrist camera by 36%, measured with the
setup check at the lamp setting used. ACT synchronous and π0.5 with RTC took
turns on each placement. Each condition is compared with the unchanged runs of
the same session, placement by placement, and only described; eight
placements cannot support a test.

**Session.** 17:12–18:34, 48 runs, none redone, no hand in any run. The stand
camera had been re-plugged and realigned beforehand (1.4 / 2.7 / 3.2 px from
the reference, about 1° of rotation). One score was corrected: in a lamp run
π0.5 still held the box over the bin when the 40 s ran out, and it fell in
only as the arm returned home, so it counts as a failure. The joint-data check
had scored it a failure already and agreed with the operator on the other 47.

| Placement | ACT unchanged | ACT card | ACT lamp | π0.5 unchanged | π0.5 card | π0.5 lamp |
|---|---|---|---|---|---|---|
| 1 right edge, vertical | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ |
| 2 left edge, horizontal | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| 3 centre toward bottom-left, vertical | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| 4 centre toward bottom-right, horizontal | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ |
| 5 centre toward top-left, vertical | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 6 right edge, diagonal | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 7 top edge, vertical | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| 8 left edge, diagonal | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ |
| In the bin within 40 s (within 25 s) | 8/8 (7) | 5/8 (5) | 7/8 (7) | 5/8 (4) | 3/8 (2) | 3/8 (3) |

- **The card.** Against the unchanged runs, it broke three placements for each
  policy, the same three (1, 4, 8), and π0.5 gained one (7). In five of the
  eight card failures the gripper went to the card or closed between box and
  card; twice π0.5 hovered over the card and never closed. ACT has no language
  input; π0.5 is told to pick up the medicine box and was distracted all the
  same. On placement 1 the box had sat under the gripper's start pose in the
  unchanged runs but farther out in the card runs, so that loss may not be the
  card's doing; without placement 1 the card broke two placements for each.
- **The lamp.** ACT lost one placement (6, an off-centre grasp). π0.5 lost three
  (1, 4, 5: a grasp that did not lift, a close beside the box, a drop) and
  gained one (7). The white top of the box washes out in the wrist camera.
- **The session as a whole.** ACT 20/24, π0.5 11/24. π0.5 managed only 5/8
  unchanged on placements it had solved that morning, perhaps because the
  camera had been realigned, the placing differed slightly, or simply by
  chance. Without the in-session unchanged runs, π0.5's 3/8 under the lamp
  would have read as a fall from 8/8. Over the 24 pairs ACT succeeded alone 10
  times and π0.5 once, but the pairs repeat the same eight placements and the
  analysis was fixed as descriptive, so this is not offered as a significant
  difference. It runs opposite to set 1.

## 10. Random placements

18 trials of π0.5 with RTC (18:26–19:10, 40 s each). The operator put the box
anywhere in the start area at any angle (`eval_trials.py --free`). 20 were
planned; the run stopped at 18 when Esc was pressed while trial 19 was
loading, before the arm was connected.

| Setup | Trials | In the bin | Failures |
|---|---|---|---|
| Box flat, random position and angle | 15 | 12 | Trial 3: box on a marker sheet at the edge of the start area, closed twice without lifting. Trial 5: gripped by one end, knocked against the bin's front wall on the way and fell outside; the gripper opened over the bin afterwards. Trial 12: released on the bin's near rim, fell outside |
| Distractor objects (a smaller coloured box; in trial 9 also a printed card) | 2 | 0 | The gripper never closed |
| Box standing on its end | 1 | 0 | Never lifted; the gripper closed once beside it |

Successes released after a median of 11.3 s (3.7–19.0). The loop ran at 15.0 Hz with a longest gap of 137 ms, and there
were no errors. Trial 16 (standing box) was scored a success at the time.
Reviewing the video and joint data showed the box never left the table, so it
was re-scored as a failure; the CSV records why.

**Were these placements new?** Camera images could not answer this: at the
start pose the arm hides most of the box from the stand camera, and the wrist
camera rarely sees it. Instead, [scripts/placement_coverage.py](../scripts/placement_coverage.py)
takes the joint readings at the first gripper close. The base angle gives the
box's direction and the elbow its distance. The gripper's angle on the table,
(wrist roll − base) mod 180°, gives its orientation: about 88° horizontal,
about 0° vertical. The same is computed for the 100 training demos that
contain a grasp. Each value is scaled (training standard deviation for base
and elbow, 52° for orientation), and a placement counts as new if its nearest
demo is farther than the 90th percentile of the demos' own leave-one-out
nearest distances. All 16 random trials with a grasp fall inside, the nearest
demo within 7° of base angle and 20° of orientation. The demonstrations
(7 positions × 4–5 orientations, plus free and slightly rotated placements)
already cover flat placements in the start area densely. These trials measure
generalisation within that coverage, not out of distribution. Distractors and
a standing box were genuinely new, and all three failed. For trials without a
good grasp the measure is where the policy tried to grasp, not where the box
was.

**Where the joint-data check disagreed.** It disagreed with the operator twice
in this session, after 120 agreements. In trials 5 and 12 the gripper opened at
base readings 1676 and 1674, inside the 1509–1692 range, with the box outside
the bin. All 84 successes across every evaluation opened between 1549 and 1655,
so the widened upper bound is too generous there (all 108 successes to date
still fall in 1549–1655). The range was left unchanged
and the blind spot recorded. In trial 17 the box was already under the gripper.
It closed in the first three frames, which pushed the old mean-of-five opening
value up and hid the close. The opening value is now the minimum of the first
five frames; re-running every earlier session left all outcomes unchanged.

## 11. A third batch of demonstrations (Nov 22–24)

**Why.** Across sessions, π0.5's failures sat at the grasp: with RTC on the
fixed placements, 7 of 11 failures gripped one end of the box and 7 of 11 lost
it after lifting. In the last second before the first close its arm moves at
about 360 counts/s (summed over five joints), against 51 in the demos and
49–77 for ACT. Its first close in failures also reaches only 1580 (1760 in
successes, 1729 in the demos). The plan, fixed before recording, was to make
the pause and the squeeze that the demos already contain more pronounced.

**Data.** 50 demos were planned on the set-1 positions only (20 positions × 2,
the second pass a few centimetres off, plus 10 random), so that set 2 stayed
unseen. The prompter added "pause above the middle, squeeze, lift straight
up". 48 were kept after checking each one (14,793 frames). The pause came
through: median joint speed in the last second before the first close was 12
counts/s, against 54 in batches 1–2. The squeeze did not: commanded minus
measured gripper position was at least 10 counts after the first close in 54%
of demos, against 83%. The clean dataset has 150 demos and 40,932 frames.

**Training.** π0.5 was fine-tuned again from `pi05_base`. The recipe was
unchanged, with steps scaled to the data (12,000 × 40,932 / 26,139, rounded to
18,000; 22 h 10 min). ACT was retrained on the same data (100,000 steps,
3 h 27 min).

**Evaluation** (Nov 24, set 2, both with RTC, interleaved, 40 s, all 40 trials
valid). One old-π0.5 success was re-scored as a failure after the video
showed the box stuck between the open fingers at 40 s; the new model's run at
the same placement looked the same and was already scored a failure. No
operator help was found.

| | π0.5 v3: 150 demos, 18k steps | π0.5: 102 demos, 12k steps | Paired: only v3 / only old |
|---|---|---|---|
| Box in the bin within 25 s (joint data, primary) | 10/20 | 14/20 | 3 / 7, p = 0.34 |
| Success within 40 s (operator) | 11/20 | 14/20 | 3 / 6, p = 0.51 |
| Median joint speed in the last second before the first close (counts/s) | 348 | 321 | demos 12 (batch 3), 54 (batches 1–2) |
| Firm grip after the first close | 4/16 | 5/18 | demos 54%, 83% |
| Median time of the first close | 11.3 s | 7.1 s | |
| Gripper never closed | 4 | 2 | |
| Failures gripping one end (labelled) | 3/9 | 3/6 | |

The old model's 14/20 matches its 13/20 on the same placements on Nov 22.
The new model did not learn to stop before closing, and it gripped no more
firmly. Three of its failures hovered over the box until 28–33 s before
closing. It had both more data and more steps, so the change cannot be pinned
on either. Because the demos themselves did not squeeze harder, only the pause
half of the idea was tested. The planned session of ACT v3 against π0.5 v3 was
not run (section 12).

## 12. The wrist stops at ±91° (Nov 25)

**Symptom.** During teleoperation the follower's wrist roll (ID 5) stopped
following past about 90° clockwise, then jumped once the leader had turned
further. In the demo data, when the leader goes below about 1000 counts the
follower holds at 1000–1010, up to 340 counts behind. It then jumps within one
frame to about 686, and jumps back on the return.

**Tests** ([scripts/wrist_check.py](../scripts/wrist_check.py)):
- **Torque off, turned by hand.** There is no restoring force, and readings
  are continuous from 2500 to 117 counts (0° to 170° clockwise), at most 22
  counts per 20 ms, with no gap. The encoder is fine. Torque only went off
  when the firmware's broadcast command (61) was sent as well as the servo
  torque command (98).
- **Torque on, only the wrist stepped** from 1150 to 650 and back in steps of
  25. It follows to 1025 (error 1–3 counts), holds at 1008 for every target
  from 1000 to 700, and jumps to 686 at 675. It jumps back to 1007 at 700 on
  the way back and follows again from 925. The path is identical in both
  directions, with no hysteresis.

That is a position limit, not friction. Wrist flex (ID 4) also stops at 3087
when commanded to 3168, symmetric with 1008. Both joints are held within
about ±1040 counts (±91.4°) of centre, and roll commands beyond about ±1360
jump to 686 or 3410 (about ±120°). The vendor URDF's joint limit of
±2.09 rad (±1362 counts) matches the jump points. The limit lives in the servo
settings or the co-processor firmware; the driver used here sets none.

**Effect on the data.** The leader has no limit, so demos that cross 90°
record targets the follower never reached, several hundred counts away. That
was 7 of the first 102 demos (1.6% of frames) and 10 of the 48 in batch 3
(6.4% of frames). In 5 of the new π0.5's 9 failures the commanded wrist sat
in the dead zone (command below 960, reading above 990) for 7.7–22 s. Those
include two of the three late closes; the old model's failures spent at most
4.8 s there. A plausible story is that batch 3 taught the new model to turn
past 90°, the follower stayed put, and the policy kept adjusting over the
box. That is a correlation; the stalls could follow from failing rather than
cause it. Collection and training stopped here. Removing the limit would mean
changing servo or firmware settings, then recording again.

## 13. A scripted pick-and-place with Claude as the orchestrator (Nov 25–28)

**Idea.** Both policies failed mostly at the grasp. This experiment keeps the
task and the scene and takes learning out of the grasp. A short program does
the motion; Claude Code decides the order of steps, looks at the camera
images and stops when something looks wrong. The code is in
[agent/](../agent/).

**Perception.** [agent/vision.py](../agent/vision.py) aligns each stand-camera
frame to a reference frame with an affine fit to the ArUco markers, so a
camera knocked a few pixels still lines up. Inside the marker area it finds
the largest blob of the box's colour and fits a minimum-area rectangle, giving
the centre and angle. One end of the box has an orange print the colour of the
desk and is missed, which shifts the centre about 1 cm along the long side.

**Grasp poses: two dead ends and what worked.**
- **From the demos.** The box is often hidden by the arm in the first frame,
  so only about 80 of 147 demos were usable. The leave-one-out error was a
  median of 52–54 counts at the elbow and wrist pitch, worst 120–146.
- **From the vendor URDF**, fitting joint offsets, signs and gripper length.
  Unconstrained, many solutions matched the demo grasps to 3 mm but put the
  grasp height anywhere from −4 cm to +26 cm. With physical constraints the
  best was still off by 1–4 cm. It was dropped.
- **20 hand-taught grasps** (`agent/teach.py`). For each: a photo with the arm
  out of view, a pose about 5 cm above the box, and the grasp.
  [agent/grasp_map.py](../agent/grasp_map.py) fits base, shoulder and elbow as
  ridge-regularised quadratics in the box centre. Wrist pitch follows from
  keeping the gripper vertical (shoulder + elbow − wrist pitch had a standard
  deviation of only 30 counts across the taught grasps). Wrist roll is
  interpolated from the box angle with a 180° period and kept within ±1030
  counts. Leave-one-out error: base median 24 counts (about 1 cm), worst 74;
  elbow and wrist pitch median 33–38, worst 140–160, all three worst points at
  the edge of the area.

**Commands and safety** ([agent/robot.py](../agent/robot.py)). Claude can run
only `./r` with one of park, look, hover, wrist, descend, grip open|close,
lift, front, place and state. Each runs as its own process and prints one line
of JSON.
- Targets are clipped to each joint's 0.5–99.5% range in the demos.
- Moves are straight lines in joint space at up to 400 counts/s (200 when
  descending).
- hover climbs vertically, crosses at height and comes down over the box. The
  first version interpolated directly from the rest pose and pushed the box
  away on the way.
- A box outside the taught area is refused.
- The phase order hover → descend → lift → place is checked from a state file.
- The gripper stops 40 counts past contact, and the commanded value is kept so
  that later commands do not relax it. A bug that did relax it in `lift` was
  found on the first run and fixed.
- "Holding" means a reading between 1350 and 2080 with the command at least
  15 counts ahead. An empty close reads 2096–2109; a grasp across the box's
  narrow side reads 2033.
- Moving commands announce themselves by voice.

**Procedure** ([agent/CLAUDE.md](../agent/CLAUDE.md)): park → look, check the
outline → hover → wrist photo → descend → close, check holding → lift → stand
photo, check the box is off the table → place → look. The wrist photo is
checked for two things: the box is between the fingers, and there is visible
table between each finger and the box's long edge. That second rule came from
a run on Nov 26 where a finger landed on the box edge during the descent and
flipped the box onto its narrow side: the wide face is almost as wide as the
open gripper. Up to three attempts; any `ok: false` or wrong-looking image
means stop and report. Claude Code asked for confirmation before every moving
command.

**Evaluation** (Nov 26–28, set 2, one trial per placement,
[results/agent_trials.csv](../results/agent_trials.csv)). The rules were fixed
beforehand. A trial succeeds only if the box ends in the bin with nobody
touching it and without the agent stopping to ask. Its own retries count.
Refusals and stops are failures. Confirming moving commands is not help. The
operator scored each trial by key. Twice the operator pressed S on a trial
where the agent had stopped, and the tool overrode it to F. No code changed during the test.

| | Trials |
|---|---|
| Success, first attempt | 12 |
| Wrist check failed (finger over the box edge); in one of them two empty closes came first | 3 |
| Refused: outside the taught area | 1 |
| Wrist image too dark to judge | 1 |
| Shoulder short of target, descend refused | 1 |
| Box not found (a missed marker's mask covered it) | 1 |
| Too few markers detected | 1 |

- **Successes.** Each took 75–98 s from the operator's key to the end, median
  83 s. All 12 boxes that were lifted ended in the bin.
- **Empty closes.** In trial 5 both closes ended above the box: the grasp
  height near the edge of the area was too high, as the leave-one-out errors
  predict.
- **Dark image.** Trial 11 had a mean wrist-image brightness of 44 against
  105–123 normally, with the box beside the base and the wrist roll near its
  limit, probably in the arm's own shadow under fixed exposure. Trial 19, at
  almost the same spot, was normal.
- **Shoulder.** In trial 12 the shoulder sat 77–94 counts above its target at
  hover, and descend refuses beyond 60. Every hover the day before had been
  within 3 counts. The arm had held torque at park for about 13 h; after a
  power cycle the error was −3. In the same trial Claude sent `grip close`
  without waiting for the refused `descend`, which broke the one-command-at-
  a-time rule. The gripper closed in the air, and the box was not touched.
- **A wrong key, corrected.** In trial 14 the agent's run looked normal
  (holding after close and lift, and the table empty after place), but the
  operator pressed F. Asked afterwards, the operator confirmed it was the wrong
  key and the box was in the bin, so the trial was re-scored as a success on
  Nov 28. The CSV note records the change.

Next to the policies on the same placements four days earlier (ACT 13/20,
π0.5 RTC 13/20; not interleaved, so no test), the agent fails differently. It
never fumbles a grasp it commits to; it stops instead. Placement by placement
it succeeded alone 4 times against ACT's 5, and 3 times against RTC's 4. The
motion looks smooth because it is planned once per move and executed open
loop. The same property means nothing corrects an off-centre box: three of
the failures needed only a shift of a centimetre or two.

### Version 2: re-centring from the wrist camera (Nov 28)

**Automatic segmentation, tried first and dropped.** The first plan was to
segment the box in the wrist image and compute its offset. On the 31 saved
wrist photos, several colour rules were tried: the blue print plus the white
border, and "not desk-coloured". All were fooled by washed-out desk, arm
shadows or print in shadow, including on trial 17's photo, the case that most
needed it.

**What was built instead** ([agent/robot.py](../agent/robot.py),
[agent/CLAUDE.md](../agent/CLAUDE.md)):
- **Ruler.** `wrist` also saves the photo with a ruler on row 330: a tick
  every 10 px, a number every 50. The open fingers' inner edges are marked at
  x ≈ 204 and 498 (fixed in the image; located from a dark-pixel frequency
  map over the 31 photos), and the midline at 351. Claude reads where the
  box's long edges cross the ruler.
- **`align L R`.** With offset e = (L + R)/2 − 351, the command does nothing
  if |e| ≤ 12 and both gaps (L − 204, 498 − R) are at least 15. Otherwise it
  moves the target across the box (perpendicular to its long axis in the
  reference frame) by −e/g reference pixels and returns to hover. Each step is
  capped at 8 px and the total at 20; the coverage check still applies.
- **The gain g** (wrist px per reference px) is measured from consecutive
  calls on the same box, (e₂ − e₁)/step. A wrong sign therefore corrects
  itself on the second move. Measured values are normalised for the wrist
  branch (θ or θ ± 180°, which mirrors the image) and averaged in
  `agent/calibration/wrist_align.json`.
- **Offline check.** In a simulation with a fake arm, it converged in 1 move
  with the right sign and 2–3 with the wrong one, for gains of 6–15.
- **Calibration on the robot** (not scored): three boxes, each centred in
  2–3 moves. The first-guess sign was right. Measured gains were 4.6–6.3,
  about 5.4 on average. The code was then committed and frozen.

**Markers.** Markers are now detected on the full 1920×1080 frame rather
than on a 640×360 copy upscaled three times. If fewer than 4 are found, up to
3 shots are taken and the best one is used. A missed marker's paper is
blanked with a square the size of the paper instead of a larger circle. On
the 49 saved look images this changed only one outcome: trial 15 of v1, now
found.

**Evaluation** (Nov 28, set 2, same rules as v1,
[results/agent_v2_trials.csv](../results/agent_v2_trials.csv)):

| Set 2 | Agent v2 | Agent v1 | ACT, 102 demos | π0.5, RTC |
|---|---|---|---|---|
| Box in the bin | 18/20 | 12/20 | 13/20 | 13/20 |

- **Successes.** All 18 came on the first attempt. The box was found 18
  times, and `align` needed no move 4 times, one move 11 times and two moves
  3 times.
- **Boxes v1 would have stopped.** Before the first move, 5 boxes had a
  finger over or within 15 px of an edge (trials 2, 11, 13, 15, 17). v1 would
  have stopped all five; v2 grasped all five.
- **Final offset.** Within 11 px in every trial.
- **Time.** Trials took 74–116 s (median 97 s, against 83 s in v1).
- **The two failures were vision.** In trial 18 the box touched marker 3's
  paper and the merged white blob, 137×36 px, exceeded the 115 px length
  limit. In trial 4 the blob was 39×28 px, under the 40 px minimum; the box
  appeared to lie on its side, which was not confirmed.
- **Gains that are not the code.** Trial 8 was placed further in than in v1,
  so the coverage check did not refuse it. The dark wrist photo and the
  shoulder fault behind v1's trials 11 and 12 did not recur.
- **Paired, descriptive only.** v2 alone succeeded 8 times and v1 alone 2
  (exact sign test p = 0.11). Against ACT it was 6 to 1, against RTC 7 to 2.
- **One trial with a narrow-face grasp.** In trial 16, a box tilted about 20°
  closed the gripper to 2044, consistent with a narrow-face or skewed grasp.
  It still held and reached the bin.

## 14. Problems found along the way

| Problem | How it showed | What was done |
|---|---|---|
| Garbage first servo reading | Right after connecting, the follower often reads wrist and gripper at 4095 / 544 / 4095. LeRobot stores that reading as the pose to return to after a trial | [rollout_safe.py](../scripts/rollout_safe.py) and [record_safe.py](../scripts/record_safe.py) wait for two consistent good readings and re-read implausible ones. On the first evaluation day the guard caught a bad first reading in 11 of 21 runs |
| Follower servo read faults | Joints 4–6 read as 16385 / 544 / 8192 and reads take 25 ms instead of 5 ms: 40% of reads idle and 89% under load on one day | Reseating and power-cycling; the setup check polls the follower for a while before each session |
| Wrist camera dropping off USB | Once during each batch | Cable routed along the arm with slack; fixed exposure re-applied after every reconnect (the camera reverts to auto) |
| Stand camera knocked | 14 px and 1.7° off between trials 19 and 20 of the first evaluation | Trial 20 voided and re-run; [align_camera.py](../scripts/align_camera.py) speaks the pixel offset while the camera is adjusted (back to about 4.5 px, 0.2°) |
| Crash on an empty episode | A key pressed exactly at the reset timeout ended the next episode before its first frame; the vendor code crashes when saving it | record_safe.py ignores keys pressed before recording starts and skips empty episodes |
| Arm dropping on exit | The vendor default turns the torque off when the program exits, even mid-motion | `disable_torque_on_disconnect: false` in every config |
| Stalls missing from the recording | A control step that overruns records no frame, so frame counts understate elapsed time | Per-frame timestamps saved with every trial and used in all timing |
| Serial write timeout under RTC | See section 7 | Write timeout raised to 0.5 s |
| Operator helping during runs | Found on Nov 22 while labelling failures: the operator's hand putting a dropped box back in 13 runs, four of which then succeeded | Those four scored as failures; releases after a hand are ignored by the joint-data check; a spoken "hands off" at the start of each run (section 8) |
| Stand camera at USB full speed | After a re-plug on Nov 23 it enumerated at 12 Mbit/s and delivered only 160×120; the setup check failed on resolution | Re-plugged until it came up at 480 Mbit/s; the setup check now catches this before recording |
| GPU shared during a trial | An unrelated offline experiment ran on the GPU during the last 7 s of RTC trial 8 | No visible effect (longest frame gap 81 ms); nothing else runs on the GPU during evaluations |
| Wrist torque would not switch off | The servo torque command alone left the wrist stiff | Sending the firmware's broadcast command as well (section 12) |
| Shoulder sagging after holding torque all night | Agent trial 12: shoulder 77–94 counts short at hover, descend refused | Power cycle; switch the arm off between sessions |
| Stand camera off the bus | Dropped at 22:13 on Nov 27 with USB protocol errors (-71) and did not come back | Re-plugged; marker positions matched the day before within 0.2 px |
| Marker knocked | Marker 3 moved about 25 px while the box was being placed | Put back and checked against earlier frames before continuing |

## 15. Limitations

- 20 placements per set. No comparison reaches p < 0.05, and the π0.5 lead on
  set 1 was not repeated on set 2.
- Set 1 ran in consecutive blocks and could not be blind. Set 2 was
  interleaved, but the operator could tell π0.5 by its longer load. The 45-
  against 102-demo comparison was interleaved and blind.
- The operator helped during 13 runs, 10 of them π0.5, and the four that then
  succeeded were re-scored only after a video review. The scan that found them
  misses a hand that does not cross the frame edges. In random trial 17 the
  operator took the box out of the bin after the success; that score stands.
- One task, one object, one scene. Random flat placements stayed within the
  training coverage. The robustness session changed one thing at a time on
  eight placements; it shows what breaks, not how often.
- The camera position differed slightly between days (rotation 0.2° on Nov 17,
  1.35° on Nov 18 and early Nov 22, about 1° from the afternoon of Nov 22). Comparisons are within one session, apart from
  the planned pooling of the two placement sets.
- The joint-data check cannot tell whether the box is still in the gripper,
  where it lands, or whether someone helped.
- Failure causes were labelled by one person from still frames; 12 of the 70
  labels are low-confidence.
- Latency is reported as per-prediction time and frame intervals. The
  camera-to-motion delay was not measured; with a static box it does not
  decide the outcome.
- The π0.5 recipe freezes the vision encoder, unlike OpenPI's LoRA recipe. The
  vendor's RTC differs from the paper (no backpropagation through the network)
  and skips one action per chunk switch.
- ACT and π0.5 use different chunk lengths (30 and 50); both re-plan about
  every 30 steps.
- The retrained models were half evaluated: π0.5 v3 against the old π0.5
  only. The wrist limit is in every batch of training data.
- The scripted agent is not autonomous. Every moving command was confirmed by
  the operator, who stayed by the arm. Its grasp poses come from 20 taught
  examples, so it is tied to this box, desk and marker layout and is least
  accurate at the edge of the area. Its only closed loop is v2's re-centring:
  across the box, before the descent, and dependent on Claude reading the
  ruler. Each version was evaluated once, days after the policies, and one v1
  trial was re-scored after the operator reported a wrong key.

## 16. Next steps

The project is closed (2026-11-28); no more data collection or training is
planned. What would come next:

- Remove the wrist limit (servo or co-processor settings), then re-record
  the demos that crossed 90°.
- Make the agent's box detection on the stand camera robust to the box
  touching a marker's paper, the cause of one of v2's two failures. Then
  replace Claude's ruler reading with a detector trained on the ruler photos
  collected so far.
- Quantify the jitter of each controller from the logged joints (jerk,
  jumps at chunk boundaries, speed at the first close), and compare execution
  strategies for chunked policies.
- Demonstrations with distractors and with the box standing, then positions
  outside the start area, which would be genuinely new.
- Train the vision encoder as OpenPI does, on a larger GPU.
- For a task with moving objects, measure camera-to-motion delay with the
  high-speed video method from project 1.
