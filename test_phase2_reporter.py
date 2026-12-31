import re
from agents.reporter import run_reporter
from tests.mock_state import get_mock_state


def main() -> None:
    state = get_mock_state()
    valid_claim_ids = {c.claim_id for c in state["claims"]}

    print("Running Reporter Agent against mock_state...\n")
    result = run_reporter(state)

    draft = result["draft_report"]
    print(draft)
    print("\n" + "=" * 60)
    print("Audit Event:", result["audit_events"][0])

    # Automated Phase 2 Checks
    cited_ids = set(re.findall(r"\[(C\d+)\]", draft))
    invalid_ids = cited_ids - valid_claim_ids
    raw_urls = re.findall(r"https?://\S+", draft)

    print(f"Cited Claim IDs found: {sorted(cited_ids)}")
    assert len(cited_ids) > 0, "Draft report has zero [C#] citations!"
    assert not invalid_ids, f"Hallucinated Claim IDs found: {invalid_ids}"
    assert not raw_urls, f"Raw URLs leaked into draft_report: {raw_urls}"
    assert "Epistemic Breakdown Matrix" in draft, "Missing Epistemic Breakdown Matrix!"

    print("\nAll Phase 2 Reporter checks PASSED!")


if __name__ == "__main__":
    main()