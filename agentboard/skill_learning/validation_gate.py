def should_accept_candidate(active_metrics, candidate_metrics):
    """
    Compare validation performance lexicographically:
    Success Rate > Progress Rate > Grounding Accuracy.

    Candidate is accepted only if it is strictly better.
    """

    active_score = (
        active_metrics["success_rate"],
        active_metrics["progress_rate"],
        active_metrics["grounding_acc"],
    )

    candidate_score = (
        candidate_metrics["success_rate"],
        candidate_metrics["progress_rate"],
        candidate_metrics["grounding_acc"],
    )

    return candidate_score > active_score