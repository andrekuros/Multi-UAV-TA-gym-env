"""Regenerate docs/scenarios.md table rows from the registry (prints markdown rows)."""
from mUAV_TA.scenarios import CASE_SPECS


def _fmt(d):
    return " ".join(f"{k}×{v}" for k, v in d if v) or "–"


for name, s in CASE_SPECS.items():
    share = s.get("share_knowledge")
    print(f"| `{name}` | {s.get('label', '')} | {_fmt(s['agents'].items())} | {_fmt(s['tasks'].items())} | "
          f"{_fmt(s.get('threats_list') or [])} | {s.get('arrival_rate', 0)} | {s.get('sense_radius') or '–'} | "
          f"{s.get('threat_delay') if s.get('threat_delay') is not None else '–'} | {s.get('window_length') or '–'} | "
          f"{'yes' if share else ('no' if share is False else '–')} | {s.get('fail_rate', 0)} |")
