import config
from state import ClaimRecord, SourceRecord, merge_claims, merge_sources
from tests.mock_state import get_mock_state


def main() -> None:
    state = get_mock_state()

    print("=== 1. Config Constants ===")
    print(
        f"FAST_MODEL={config.FAST_MODEL}, REASONING_MODEL={config.REASONING_MODEL}, "
        f"MAX_ITERATIONS={config.MAX_ITERATIONS}, MAX_GROUNDING_RETRIES={config.MAX_GROUNDING_RETRIES}"
    )

    print("\n=== 2. Mock State Loaded ===")
    print(f"Query: {state['user_query']}")
    print(f"Sub-questions: {len(state['research_plan'])}")
    print(f"Sources: {len(state['sources'])} | Claims: {len(state['claims'])}")

    # Verify status breakdown
    statuses = [c.epistemic_status for c in state["claims"]]
    assert "VERIFIED" in statuses
    assert "CONFLICTING" in statuses
    assert "OUTDATED" in statuses
    assert "UNVERIFIED" in statuses
    print(f"Claim statuses: {statuses}")

    print("\n=== 3. Testing merge_sources & merge_claims Reducers ===")
    updated_s1 = state["sources"][0].model_copy(update={"authority_tier": 3})
    merged_s = merge_sources(state["sources"], [updated_s1])
    assert len(merged_s) == len(state["sources"]), "merge_sources duplicated a record!"
    assert next(s for s in merged_s if s.source_id == "S1").authority_tier == 3

    updated_c6 = state["claims"][-1].model_copy(update={"confidence": 0.40})
    merged_c = merge_claims(state["claims"], [updated_c6])
    assert len(merged_c) == len(state["claims"]), "merge_claims duplicated a record!"
    assert next(c for c in merged_c if c.claim_id == "C6").confidence == 0.40

    print("All Phase 1 checks PASSED!")


if __name__ == "__main__":
    main()