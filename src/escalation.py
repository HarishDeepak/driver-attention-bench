"""Escalation for an inattentive / unresponsive driver (Euro NCAP 2026 idea): warn -> slow -> minimal-risk stop in lane.
Pure Python, no CARLA: step() returns (level, target speed) and the CARLA demo applies it."""

# MRM trigger = SD-202 test hold times (eyes closed 13 s / gaze away, or a closed/away mix, 14 s), NOT the definition: Euro NCAP Driver Engagement
# calls a driver unresponsive at eyes closed >= 6 s or no gaze return 3 s after a warning (emergency function by ~12-13 s),
# so this MRM may start later than the rule allows; classifying at 6 s / 3 s is the planned change. SLOW_S, SLOW_KMH, MRM_DECEL, RECOVER_S are our assumptions.
UNRESP_CLOSED_S, UNRESP_AWAY_S = 13.0, 14.0
SLOW_S, SLOW_KMH, MRM_DECEL, RECOVER_S = 8.0, 60.0, 2.0, 2.0


class Escalation:
    def __init__(self, cruise_kmh=80.0):
        self.cruise, self.level, self.target = cruise_kmh, "ok", cruise_kmh
        self.closed0 = self.away0 = self.inatt0 = self.att0 = self.t_last = None

    def step(self, t, closed, away, warned, speed_kmh, drowsy=0):
        """closed/away: DMS booleans this frame; warned: kinds fired this frame (dms_core.Monitor.step); speed in km/h;
        drowsy: drowsiness.Drowsiness level. Level 3 (repeated microsleeps) adds a degraded mode: speed capped at SLOW_KMH while
        the driver is otherwise attentive (our assumption: Euro NCAP asks only for sensitive ADAS, no production system found that
        slows a drowsy driver). The unresponsive-driver path (MRM) is unchanged and still needs the 13 s / 14 s timers."""
        lvl, tgt = self._step(t, closed, away, warned, speed_kmh)
        return ("degraded", min(tgt, SLOW_KMH)) if drowsy >= 3 and lvl in ("ok", "warning") else (lvl, tgt)

    def _step(self, t, closed, away, warned, speed_kmh):
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last = t
        self.closed0 = (t if self.closed0 is None else self.closed0) if closed else None
        self.away0 = (t if self.away0 is None else self.away0) if away else None
        inatt = closed or away
        self.inatt0 = (t if self.inatt0 is None else self.inatt0) if inatt else None
        # recovery needs eyes seen open: unknown eyes (dark lenses) used to count as attentive and cancelled an MRM after 2 s
        self.att0 = (t if self.att0 is None else self.att0) if closed is False and not away else None

        if self.level == "stopped":
            return self.level, 0.0
        if self.level != "ok" and self.att0 is not None and t - self.att0 >= RECOVER_S:
            self.level = "ok"  # target ramps back up below, no jump to cruise after slowing / an MRM
        elif (self.closed0 is not None and t - self.closed0 >= UNRESP_CLOSED_S) or \
                (self.inatt0 is not None and t - self.inatt0 >= UNRESP_AWAY_S) or self.level == "mrm":  # away or a closed/away mix
            if self.level != "mrm":  # start the ramp from the current speed, once
                self.target = min(self.target, speed_kmh)
            self.level = "mrm"
            # time-based ramp: feeding the measured speed back every tick let any controller overshoot ratchet the target down
            # (seen in CARLA: ~5 m/s2 instead of 2)
            self.target = max(0.0, self.target - MRM_DECEL * 3.6 * dt)
            if self.target == 0.0 and speed_kmh < 1.0:
                self.level = "stopped"
        elif self.inatt0 is not None and t - self.inatt0 >= SLOW_S and self.level in ("warning", "slowing"):
            self.level, self.target = "slowing", SLOW_KMH
        elif set(warned) - {"dms_unavailable"} and self.level == "ok":  # "unavailable" is a notice, not inattention
            self.level = "warning"
        if self.level in ("ok", "warning"):  # after recovery: back to cruise at the MRM rate (2 m/s2), not in one step
            self.target = min(self.cruise, self.target + MRM_DECEL * 3.6 * dt)
        return self.level, self.target


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from dms_core import Monitor

    def sim(closed_until, total, hz=20):
        e, m, v, seen = Escalation(), Monitor(), 80.0, []
        for i in range(int(total * hz)):
            t = i / hz
            c = t < closed_until
            lvl, tgt = e.step(t, c, False, m.step(t, c, False), v)
            v = tgt  # ideal speed tracking
            if not seen or seen[-1][1] != lvl:
                seen.append((round(t, 2), lvl))
        return seen

    unresp = sim(closed_until=1e9, total=40)
    assert [l for _, l in unresp] == ["ok", "warning", "slowing", "mrm", "stopped"], unresp
    assert dict((l, t) for t, l in unresp)["mrm"] == 13.0
    # the MRM ramp is 2 m/s2 even if the car brakes harder than asked (speed below target must not pull the target down)
    e, m = Escalation(), Monitor()
    for i in range(int(13 * 20) + 1):
        e.step(i / 20, True, False, m.step(i / 20, True, False), 60.0)
    lvl0, tg0 = e.level, e.target
    _, tg1 = e.step(13.0 + 1.0, True, False, [], 30.0)  # 1 s later, car already far slower than the target
    assert lvl0 == "mrm" and abs((tg0 - tg1) - 2.0 * 3.6 * 1.0) < 1e-6, (lvl0, tg0, tg1)
    recover = sim(closed_until=5.0, total=10)
    assert [l for _, l in recover] == ["ok", "warning", "ok"], recover
    # drowsiness level 3 caps the speed while attentive, but never delays or replaces the MRM
    e = Escalation()
    assert e.step(0.0, False, False, [], 80.0, drowsy=3) == ("degraded", 60.0) and e.step(0.05, False, False, [], 80.0, drowsy=2) == ("ok", 80.0)
    e, m = Escalation(), Monitor()
    lv = [e.step(i / 20, True, False, m.step(i / 20, True, False), 60.0, drowsy=3)[0] for i in range(int(13 * 20) + 1)]
    assert lv[0] == "degraded" and lv[-1] == "mrm", lv[-1]
    # closed/away mix (away 2.4 s, closed 1.4 s, repeated): eyes_off_road warns, then slowing, then the MRM at 14 s of inattention
    e, m, lv = Escalation(), Monitor(), {}
    for i in range(30 * 20):
        t = i / 20
        c = t % 3.8 >= 2.4
        lv.setdefault(e.step(t, c, not c, m.step(t, c, not c), 80.0)[0], t)
    assert list(lv) == ["ok", "warning", "slowing", "mrm"] and lv["mrm"] == 14.0, lv
    # unknown eyes (None) are not attention: an MRM is not cancelled by 2 s behind dark lenses
    e, m = Escalation(), Monitor()
    for i in range(16 * 20):
        e.step(i / 20, True, False, m.step(i / 20, True, False), 60.0)
    assert e.level == "mrm" and e.step(16.0, None, False, [], 40.0)[0] == e.step(19.0, None, False, [], 40.0)[0] == "mrm"
    # recovery after an MRM: back to ok, but the target climbs at 2 m/s2 instead of jumping to cruise
    e, m, v = Escalation(), Monitor(), 80.0
    for i in range(int(16 * 20) + 1):
        t = i / 20
        lvl, v = e.step(t, t < 14.0, False, m.step(t, t < 14.0, False), v)
    assert lvl == "ok" and v < 45.0, (lvl, v)
    assert abs(e.step(17.0, False, False, [], v)[1] - (v + 7.2)) < 1e-6
    print("escalation OK", unresp, recover)
