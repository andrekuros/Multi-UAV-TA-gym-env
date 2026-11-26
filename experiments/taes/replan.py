"""Replanning policies shared by every allocator in the TAES study.

The original harness let each method decide its own cadence (Local/Global/CBBA/PI:
every 20 steps + events; learned/urgency hybrids: every 15 steps + events, forced).
That confound produced most of the reported hybrid gain. Here the replanning policy
is an explicit experimental factor, applied identically to all methods.

Spec grammar (case-insensitive, '+'-joined tokens):
    P<k>  periodic: replan when t % k == 0
    S<k>  since-last: replan when k steps have passed since the previous replan (legacy
          HungarianAllocator semantics: any event replan restarts the clock)
    E     events: new task spawned / online arrival / agent failure / allocation reset
    D     discovery: some agent's known-task set grew since the previous step
    A     always: replan every step (equivalent to P1)
Examples: "S20+E" (legacy Local/Global-Hungarian, CBBA, PI), "P15+E" (legacy hybrids), "P20+E+D", "D", "A".
Every policy also replans at t == 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Set

EVENT_TAGS = ("Reset_Allocation", "New_Threat", "Agent_Fail")


@dataclass
class ReplanPolicy:
    spec: str = "P20+E"
    period: Optional[int] = None
    since: Optional[int] = None
    _last: int = field(default=-10**9, repr=False)
    events: bool = False
    discovery: bool = False
    always: bool = False
    _prev_vis: Optional[Dict[str, Set[int]]] = field(default=None, repr=False)
    n_triggers: Dict[str, int] = field(default_factory=lambda: {"t0": 0, "period": 0, "event": 0, "discovery": 0, "always": 0})

    def __post_init__(self):
        for tok in self.spec.upper().replace(" ", "").split("+"):
            if not tok:
                continue
            if tok.startswith("P"):
                self.period = max(1, int(tok[1:]))
            elif tok.startswith("S"):
                self.since = max(1, int(tok[1:]))
            elif tok == "E":
                self.events = True
            elif tok == "D":
                self.discovery = True
            elif tok == "A":
                self.always = True
            else:
                raise ValueError(f"Unknown replan token {tok!r} in {self.spec!r}")

    def reset(self) -> None:
        self._prev_vis = None
        self._last = -10**9
        for k in self.n_triggers:
            self.n_triggers[k] = 0

    @staticmethod
    def _event_fired(events: Iterable) -> bool:
        for ev in events or ():
            tag = ev[0] if isinstance(ev, (list, tuple)) and ev else ev
            if tag in EVENT_TAGS:
                return True
        return False

    def _discovered(self, vis: Optional[Dict[str, Set[int]]]) -> bool:
        if vis is None or self._prev_vis is None:
            return False
        for name, ids in vis.items():
            if ids - self._prev_vis.get(name, set()):
                return True
        return False

    def should_replan(self, t: int, events, vis: Optional[Dict[str, Set[int]]]) -> bool:
        """Call exactly once per environment step, before the allocator."""
        fire = None
        if t == 0:
            fire = "t0"
        elif self.always:
            fire = "always"
        elif self.period is not None and t % self.period == 0:
            fire = "period"
        elif self.since is not None and t - self._last >= self.since:
            fire = "period"
        elif self.events and self._event_fired(events):
            fire = "event"
        elif self.discovery and self._discovered(vis):
            fire = "discovery"
        self._prev_vis = {k: set(v) for k, v in vis.items()} if vis is not None else None
        if fire:
            self._last = t
            self.n_triggers[fire] += 1
            return True
        return False
