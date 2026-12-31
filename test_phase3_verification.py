from agents.verification import run_verification
from state import merge_claims, merge_sources
from tests.mock_state import get_mock_state


def main() -> None:
    state = get_mock_state()

    # Wipe all labels to simulate raw output straight from Member 1's Extraction node
    state["sources"] = [
        s.model_copy(update={"authority_tier": 3}) for s in state["sources"]
    ]
    state["claims"] = [
        c.model_copy(
            update={
                "epistemic_status": "UNVERIFIED",
                "contradicts_claim_ids": [],
                "confidence": 0.5,
            }
        )
        for c in state["claims"]
    ]

    print("Running Verification Agent (gemini-4-hydrogen) on WIPED mock_state...\n")
    updates = run_verification(state)

    assert "sources" in updates and "claims" in updates, (
        f"Verification failed or skipped: {updates.get('audit_events')}"
    )

    # Simulate LangGraph's merge_sources & merge_claims reducers
    merged_sources = merge_sources(state["sources"], updates["sources"])
    merged_claims = merge_claims(state["claims"], updates["claims"])

    print("=== Updated Sources ===")
    for s in merged_sources:
        print(
            f"  [{s.source_id}] Tier {s.authority_tier} | {s.published_date} | "
            f"{s.source_type} | {s.title}"
        )

    print("\n=== Updated Claims ===")
    for c in merged_claims:
        print(
            f"  [{c.claim_id}] {c.epistemic_status:<11} | conf={c.confidence:.2f} | "
            f"contradicts={c.contradicts_claim_ids} | src={c.source_id}"
        )

    print("\n=== Audit Event ===")
    print(" ", updates["audit_events"][0])

    # Automated Phase 3A Checks
    src_by_id = {s.source_id: s for s in merged_sources}
    clm_by_id = {c.claim_id: c for c in merged_claims}

    # 1. Authority tier checks
    assert src_by_id["S2"].authority_tier == 1, "S2 (EU Official Journal) should be Tier 1!"
    assert src_by_id["S3"].authority_tier == 1, "S3 (arXiv paper) should be Tier 1!"
    assert src_by_id["S5"].authority_tier == 3, "S5 (rumor blog) should be Tier 3!"

    # 2. Epistemic & contradiction checks
    assert clm_by_id["C1"].epistemic_status == "VERIFIED", "C1 (Art 9 primary law) should be VERIFIED!"
    assert clm_by_id["C6"].epistemic_status == "UNVERIFIED", "C6 (Tier-3 blog rumor) should be UNVERIFIED!"
    assert "C4" in clm_by_id["C3"].contradicts_claim_ids, "C3 must flag contradiction with C4!"
    assert "C3" in clm_by_id["C4"].contradicts_claim_ids, "C4 must symmetrically link back to C3!"
    assert clm_by_id["C3"].epistemic_status in {"CONFLICTING", "OUTDATED"}, (
        f"Expected C3 to be CONFLICTING or OUTDATED, got {clm_by_id['C3'].epistemic_status}"
    )
    assert clm_by_id["C5"].epistemic_status in {"OUTDATED", "CONFLICTING"}, (
        f"Expected C5 (2021 draft 30M fine) to be OUTDATED or CONFLICTING, got {clm_by_id['C5'].epistemic_status}"
    )
    assert "C2" in clm_by_id["C5"].contradicts_claim_ids, "C5 must flag contradiction/supersession with C2!"

    # 3. Reducer check (no duplicated records)
    assert len(merged_sources) == 5, "merge_sources duplicated a source!"
    assert len(merged_claims) == 6, "merge_claims duplicated a claim!"

    print("\nAll Phase 3A Verification checks PASSED!")


if __name__ == "__main__":
    main()