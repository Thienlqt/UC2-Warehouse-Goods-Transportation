# Non-yielding cart experiment

## Decision fixed before training

Use the non-yielding v2 protocol. Score deterministic arrivals with no contact before the simulator deadline. A timeout or any contact is a failure. Compare the three independently trained policies (seeds 11, 22 and 33) with taught-v13 on the same scenes, without pooling repeated scenes. Require **all three** to meet both conditions.

* On the 750 cart scenes, each policy must remove at least 38 net failures (at least five percentage points) with a two-sided exact paired McNemar p-value below 0.05.
* On the 750 static scenes, each policy's one-sided 95% Wilson upper bound on the fraction of newly failed scenes must be below 2%. This conservative bound gives no credit for fixes. Require zero newly failed narrow bays and zero newly failed open, box or racks scenes.

The blind test has 750 static, 375 ordinary cart and 375 effective cart attacks. Use only one locked batch, with one run per distinct driving policy, including taught-v13 and the original reference. Reuse outcomes for byte-identical decision tables with the same parent. Do not tune on test outcomes. Count rejected proposals separately. A failed bounded route search means no witness was found. It cannot establish that a layout is impossible.

Train two rounds per seed on train only. Search current failures, mix exact failed scenes with independently drawn normal scenes, update, search again and repeat. Measure static retention after each round on select. Stop a seed on any new static failure. Choose the retained round per seed with fewest cart failures on select, breaking ties in favor of the later round. Expect the learned choices to improve both ordinary and attacked cart results. Confirm the choices on fresh confirm scenes. Release only if every seed reduces cart failures on both validation suites with no new static failures. Otherwise report validation and keep final sealed. No changes to this rule after starting.
