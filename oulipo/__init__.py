"""Oulipo-bot: teach a small model to write under exact, checkable Oulipo constraints.

Everything here is plain Python except the samplers, which need vLLM. The checker (``constraints``), the task
generator (``tasks``) and the scorer (``score``) run anywhere, with no dependency beyond the standard library.
"""
