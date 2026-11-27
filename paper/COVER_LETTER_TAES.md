# Cover letter — IEEE Transactions on Aerospace and Electronic Systems (Regular Paper)

**To:** Editor-in-Chief, IEEE Transactions on Aerospace and Electronic Systems
**Manuscript:** *When and Where to Replan: Information, Replanning Policy, and Search Posture in Multi-UAV Allocation of Perishable Tasks*
**Author:** André Rossi Kuroswiski (Brazilian Air Force) — ORCID: TODO

Dear Editor,

We submit the above manuscript as a Regular Paper. It addresses a command-and-control question
that sits squarely in the scope of TAES: in multi-UAV missions where pop-up strike, intercept and
reconnaissance tasks must be served inside hard time windows and each vehicle sees only part of
the picture, which mission-management decisions determine how many tasks are served on time?

**Summary of contributions.**
1. A factorial, paired evaluation (common random numbers, 200 test seeds per configuration,
   Holm-corrected tests) of the information model, the replanning trigger, the posture of idle
   vehicles, the allocator, and the fleet size.
2. The finding that discovery-triggered replanning and a fused team picture each change on-time
   completions more than any allocator or cost-shaping alternative tested (Hungarian, CBBA,
   performance impact, urgency shaping, deadline masking), none of which improves on Hungarian
   matching at matched conditions.
3. An exact mixed-integer upper bound on on-time completions, built as a relaxation of the simulator
   and validated by replaying its routes: the best online policy reaches 44% of it, a clairvoyant
   matching heuristic 52%, and replayed offline routes 90%, locating the remaining headroom in
   anticipatory routing.
4. An open simulator, harness, scenario registry, per-episode results and scripts, together with
   three evaluation pitfalls we identified and corrected (unequal replanning cadence across methods,
   outcome randomness that de-pairs comparisons, service progress lost on re-assignment).

**Relation to TAES.** The paper builds on assignment and UAV cooperative-control work published in
TAES and related IEEE venues (e.g., Crouse's rectangular assignment algorithm, which our Hungarian
baseline uses, and recent communication-aware allocation for UAV swarms).

**Prior dissemination.** The code and results are public on GitHub
(https://github.com/andrekuros/Multi-UAV-TA-gym-env). The manuscript has not been published and is
not under consideration elsewhere.

**Conflicts of interest.** None.

**Suggested technical area.** Autonomous and unmanned systems; command and control; mission management.

Sincerely,
André Rossi Kuroswiski
