from agents.grounding_gate import route_after_grounding, run_grounding_gate
from agents.reporter import run_reporter
from tests.mock_state import get_mock_state


def main() -> None:
    # --- CASE 1: Deterministic Regex catches hallucinated [C99] ---
    print("=== CASE 1: Hallucinated [C99] -> Expect regex block & retry to 'reporter' ===")
    s1 = get_mock_state()
    s1["draft_report"] = (
        "# Brief\n"
        "High-risk AI requires a risk management system [C1].\n"
        "All AI companies must pay a 10% global revenue tax [C99]."
    )
    out1 = run_grounding_gate(s1)
    s1_next = {**s1, **out1}
    route1 = route_after_grounding(s1_next)
    print(f"  retries: 0 -> {out1['grounding_retries']} | route: {route1}")
    print(f"  audit: {out1['audit_events'][0]['event']} -> {out1['audit_events'][0]['details']}")
    assert out1["grounding_retries"] == 1
    assert out1["final_report"] == ""
    assert out1["audit_events"][0]["event"] == "grounding_failed"
    assert "C99" in out1["audit_events"][0]["details"]
    assert route1 == "reporter"

    # --- CASE 2: Valid ID [C2], but fabricated fine amount -> Expect LLM NLI block ---
    print("\n=== CASE 2: Valid [C2] with fabricated number -> Expect NLI block & retry ===")
    s2 = get_mock_state()
    s2["draft_report"] = (
        "# Brief\n"
        "Violations of prohibited AI practices carry fines of up to 500 million EUR or 25% of global turnover [C2]."
    )
    out2 = run_grounding_gate(s2)
    s2_next = {**s2, **out2}
    route2 = route_after_grounding(s2_next)
    print(f"  retries: 0 -> {out2['grounding_retries']} | route: {route2}")
    print(f"  audit: {out2['audit_events'][0]['event']} -> {out2['audit_events'][0]['details']}")
    assert out2["grounding_retries"] == 1
    assert out2["final_report"] == ""
    assert out2["audit_events"][0]["event"] == "grounding_failed"
    assert route2 == "reporter"

    # --- CASE 3: Live Reporter -> Grounding Gate loop (with real self-correction if needed) ---
    print("\n=== CASE 3: Live Reporter -> Grounding Gate End-to-End ===")
    s3 = get_mock_state()
    for attempt in range(3):
        rep_out = run_reporter(s3)
        s3 = {
            **s3,
            "draft_report": rep_out["draft_report"],
            "audit_events": s3["audit_events"] + rep_out["audit_events"],
        }
        gate_out = run_grounding_gate(s3)
        s3 = {
            **s3,
            "grounding_retries": gate_out["grounding_retries"],
            "final_report": gate_out["final_report"],
            "audit_events": s3["audit_events"] + gate_out["audit_events"],
        }
        route3 = route_after_grounding(s3)
        print(
            f"  Attempt {attempt + 1}: event={gate_out['audit_events'][0]['event']} | "
            f"retries={s3['grounding_retries']} | route={route3}"
        )
        if route3 == "end":
            break

    assert s3["final_report"], "Expected non-empty final_report!"
    assert "## References" in s3["final_report"], "Missing programmatic References section!"
    assert "eur-lex.europa.eu" in s3["final_report"], "Programmatic References missing S2 URL!"
    assert route_after_grounding(s3) == "end"

    print("\n--- Programmatic References Preview ---")
    print(s3["final_report"].split("## References", maxsplit=1)[1].strip())
    print("\nAll Phase 4A Grounding Gate checks PASSED!")


if __name__ == "__main__":
    main()