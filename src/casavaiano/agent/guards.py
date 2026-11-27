"""Deterministic escalation rules, applied before any answer is generated.

These are business decisions, not language understanding: they belong in code, where they are
testable and cannot be talked around by a cleverly written message.
"""

from casavaiano.agent.state import Classification

ALWAYS_ESCALATE_INTENTS = {"events", "booking_change", "complaint"}
MAX_AUTO_GROUP_SIZE = 6
MAX_AUTO_UNITS = 2
MIN_CONFIDENCE = 0.6


def escalation_reason(c: Classification, live: bool = False) -> str | None:
    """live: the real property, which hosts no weddings or private events. The owner wants those
    requests declined by the assistant from the knowledge base, not handed to him."""
    declined_event = live and c.private_event
    intents = {c.intent, *c.secondary_intents} & ALWAYS_ESCALATE_INTENTS
    if declined_event:
        intents.discard("events")
    if c.intent in intents:
        return f"intent:{c.intent}"
    if intents:
        return f"intent:{sorted(intents)[0]}"
    if c.risk_flags:
        return f"risk:{sorted(c.risk_flags)[0]}"
    if declined_event:
        return None
    if c.group_size and c.group_size > MAX_AUTO_GROUP_SIZE:
        return f"group_size:{c.group_size}"
    if live and c.units_requested and c.units_requested > MAX_AUTO_UNITS:
        return f"units:{c.units_requested}"
    # Live: a vague but harmless question ("posso venire quando voglio?") goes to the answer model,
    # which can still hand over with the escalate tool; the strong model answers it (routing).
    if c.confidence < MIN_CONFIDENCE and not live:
        return f"low_confidence:{c.confidence:.2f}"
    return None


# Hand-overs about a booking itself, where the guest may also ask general questions the knowledge
# base answers (payment, cancellation rules). Complaints, refunds, safety, abuse and prompt
# injection keep the fixed acknowledgement only.
ANSWER_WHILE_HANDING_OVER = (
    "intent:booking_change",
    "intent:events",
    "risk:booking_change",
    "risk:discount_request",
    "group_size:",
    "units:",
)


SOFT_RISK_FLAGS = {"booking_change", "discount_request"}


def answers_while_handing_over(reason: str | None, c: Classification, live: bool) -> bool:
    """Live only: answer the general part of the message from the KB, and still hand it over.
    Never when anything in the message is a complaint, refund, payment problem, safety, abuse or
    prompt injection."""
    if not (live and reason and reason.startswith(ANSWER_WHILE_HANDING_OVER)):
        return False
    intents = {c.intent, *c.secondary_intents}
    return "complaint" not in intents and SOFT_RISK_FLAGS.issuperset(c.risk_flags)
