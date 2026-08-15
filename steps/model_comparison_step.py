from zenml import step


@step
def compare_models(
    production_f1: float,
    candidate_f1: float,
) -> bool:

    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        f"Production F1: {production_f1:.4f}"
    )

    print(
        f"Candidate F1:  {candidate_f1:.4f}"
    )

    improvement = (
        candidate_f1 - production_f1
    )

    print(
        f"Improvement:   {improvement:+.4f}"
    )

    # Candidate must be STRICTLY better
    should_promote = (
        candidate_f1 > production_f1
    )

    print("\n" + "=" * 60)

    if should_promote:

        print("PROMOTION DECISION: APPROVED")

    else:

        print("PROMOTION DECISION: REJECTED")

    print("=" * 60)

    return should_promote