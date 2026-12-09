"""Accept explicit user approval from the UI or a recorded chat-wide decision."""


def user_approved(decision):
    if decision.get("status") != "approved" or decision.get("reviewer") != "local_user":
        return False
    if decision.get("explicit_listening_confirmation"):
        return True
    return bool(decision.get("explicit_bulk_approval") and decision.get("approval_method") == "user_chat_bulk" and decision.get("source_message"))
