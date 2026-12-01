"""Evaluation harness: information models, replanning policies, methods, seeds and statistics.

Public API (imported lazily so ``python -m mUAV_TA.eval.run`` stays clean):

    run_episode, make_env, record_script     (mUAV_TA.eval.run)
    build_method, visibility                  (mUAV_TA.eval.methods)
    ReplanPolicy                              (mUAV_TA.eval.replan)
    seeds_for                                 (mUAV_TA.eval.seeds)
    paired_boot, signflip_p, holm, load       (mUAV_TA.eval.stats)
"""
_EXPORTS = {
    "run_episode": "run", "make_env": "run", "record_script": "run",
    "build_method": "methods", "visibility": "methods",
    "ReplanPolicy": "replan", "seeds_for": "seeds",
    "paired_boot": "stats", "signflip_p": "stats", "holm": "stats", "load": "stats",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(name)
