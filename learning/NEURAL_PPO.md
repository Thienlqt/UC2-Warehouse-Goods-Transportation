# Adversarial PPO decision rule

Frozen before the motion probe and PPO training, starting from 1db5a9f.
Compare deterministic policies against taught-v13
(`92d8c8bb8f6a07b950bfcc220e9ada8305544d9e08c53f906c1d08bb06d18c11`).
Use the pinned non-yielding v2 suites in `uc2_learning/rl/paired.py`.
Count contacts and timeouts as failures. Gain means baseline failures minus
candidate failures on identical scenes. Use the two-sided exact McNemar test.

1. On training scenes only, compare average precision for predicting cart
   contact in the next two seconds. Add the better of longer scan history
   and lidar tracks only if it beats the original inputs by at least 0.03
   and its paired scene bootstrap 95% interval for improvement excludes zero.
   Prefer tracks on ties. Initialize new input weights to zero. This probe
   measures information, not driving ability. Keep reward version 13.
2. Train three independent runs from the parent, seeds 11, 22 and 33.
   Each run has three successive updates of 393,216 environment steps each.
   Mine current failures before each update and search again after the last.
   Mix screened train failures with screened ordinary train scenes. Use
   static train states for a penalty on drift from the parent actor.
   Never use feasibility witness actions as training targets.
3. Evaluate each loop on `select` (150 cart and 150 static scenes). Protect
   open, box, racks and narrow bays by allowing zero newly failed scenes in
   each. Also allow at most two net additional static failures overall.
   A checkpoint qualifies for selection with these protections and positive
   cart gain. Complete all nine loops even if a checkpoint fails selection.
   Stop on nonfinite training, a broken contract or a failed integrity check.
4. Rank qualifying checkpoints by larger cart gain, then larger static gain,
   then lower seed, then earlier loop. Lock the top checkpoint once. If none
   qualify, stop. Evaluate only this checkpoint and taught-v13 on the fresh
   `recheck` suite. Never choose a replacement based on these results.
5. Require at least two distinct seeds to qualify on selection. On recheck,
   require the same static protections and at least 8 net fewer cart failures
   out of 150 with p < 0.05. Otherwise keep the final suite sealed.
6. Only after all validation conditions pass, reserve one paired final batch
   for the locked checkpoint and taught-v13. Apply the existing
   `cart_policy.passes` rule unchanged. Require at least 38 net fewer cart
   failures out of 750 with p < 0.05, a one-sided 95% Wilson upper bound below
   2% for newly failed static scenes out of 750, and zero newly failed open,
   box, racks or narrow-bay scenes. No retries. A pass applies to the locked
   checkpoint in this simulator.
