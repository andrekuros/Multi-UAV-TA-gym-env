"""Recording and publication-quality rendering of MultiUAVEnv episodes.

    python -m mUAV_TA.viz record   --case WPS_attn --method Team-Hungarian --replan S20+E+D \
                                   --idle patrol --seed 1 --out trace.json
    python -m mUAV_TA.viz snapshot trace.json --t 60 --views global,team,local:R1_agent0 \
                                   --out snapshot.pdf
    python -m mUAV_TA.viz animate  trace.json --views global,team --out episode.mp4
"""
from .recorder import EpisodeRecorder, load_trace, record  # noqa: F401
from .render import animate, draw_frame, draw_timeline, known_set, snapshot_figure  # noqa: F401
