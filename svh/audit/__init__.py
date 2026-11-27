"""Measurement auditing (core: session.py).

Mode A audits claims the agent declares; mode B (released) reads the agent's turns itself and checks every
point_to_3d click with an independent look at the same frame (relocalize.py).
"""


def audit_session_name(session: str) -> str:
    """Gateway session of the identity checker; it has its own ledger, so reset it with the agent's."""
    return f"audit-{session}"
