"""
CrewAI agents for evidence-grounded scientific extraction.
"""

__all__ = [
    "build_crew_phase1",
    "build_crew_phase2",
    "run_pipeline"
]


def __getattr__(name):
    if name in __all__:
        from . import crew_pipeline
        return getattr(crew_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
