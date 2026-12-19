"""Synthetic support policies. Never use these as real company policies."""
POLICIES = {
    "billing": "Billing: explain duplicate-charge review; request only the order reference. No automatic refund.",
    "access": "Access: recommend the official password reset flow; never request passwords or OTPs.",
    "technical": "Technical: ask for the error message and reproduction steps, excluding secrets.",
    "general": "General: ask clarifying questions and escalate when the policy is insufficient.",
}

def classify_ticket(ticket: str) -> str:
    """Deterministic baseline for offline demos, not a trained classifier."""
    text = ticket.lower()
    keywords = [
        ("billing", ("invoice", "charge", "refund", "payment", "receipt")),
        ("access", ("password", "login", "sign in", "locked", "account access")),
        ("technical", ("error", "crash", "bug", "timeout", "broken")),
    ]
    for category, words in keywords:
        if any(word in text for word in words):
            return category
    return "general"

def policy_lookup(category: str) -> str:
    return POLICIES.get(category, POLICIES["general"])
