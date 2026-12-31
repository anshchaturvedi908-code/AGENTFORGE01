from agents.analysis import route_after_analysis, run_analysis
from tests.mock_state import get_mock_state


def main() -> None:
    # --- CASE 1: Iter 1 with unresolved CONFLICTING claims (C3 vs C4) -> Re-plan ---
    print("=== CASE 1: Iter 1 + Unresolved Conflict -> Expect 'planner' ===")
    s1 = get_mock_state()
    s1["iteration_count"] = 1
    out1 = run_analysis(s1)
    s1_next = {**s1, **out1}
    route1 = route_after_analysis(s1_next)
    print(f"  iter: 1 -> {out1['iteration_count']} | gaps: {len(out1['gap_list'])} | route: {route1}")
    for g in out1["gap_list"]:
        print(f"   - Gap: {g}")
    assert out1["iteration_count"] == 2, f"Expected iter=2, got {out1['iteration_count']}"
    assert len(out1["gap_list"]) >= 1, "Expected at least 1 gap for C3/C4 conflict!"
    assert route1 == "planner", f"Expected route 'planner', got '{route1}'"

    # --- CASE 2: Iter 3 (max reached) + Unresolved Conflict -> HITL #2 ---
    print("\n=== CASE 2: Iter 3 + Unresolved Conflict -> Expect 'hitl_conflict' (HITL #2) ===")
    s2 = get_mock_state()
    s2["iteration_count"] = 3
    out2 = run_analysis(s2)
    s2_next = {**s2, **out2}
    route2 = route_after_analysis(s2_next)
    print(f"  iter: 3 -> {out2['iteration_count']} | gaps: {len(out2['gap_list'])} | route: {route2}")
    assert out2["iteration_count"] == 3, "iteration_count must NOT exceed MAX_ITERATIONS (3)!"
    assert route2 == "hitl_conflict", f"Expected route 'hitl_conflict', got '{route2}'"

    # --- CASE 3: Iter 3 + Human Resolved Conflict -> Reporter ---
    print("\n=== CASE 3: Iter 3 + HITL Resolution Provided -> Expect 'reporter' ===")
    s3 = get_mock_state()
    s3["iteration_count"] = 3
    s3["hitl_conflict_resolution"] = "Trust S2 (Official EU Journal, C4) as authoritative; note S1 (C3) as superseded draft."
    out3 = run_analysis(s3)
    s3_next = {**s3, **out3}
    route3 = route_after_analysis(s3_next)
    print(f"  iter: 3 -> {out3['iteration_count']} | gaps: {len(out3['gap_list'])} | route: {route3}")
    assert route3 == "reporter", f"Expected route 'reporter', got '{route3}'"

    # --- CASE 4: All SQs covered & conflicts resolved (C3 OUTDATED, C4 VERIFIED) -> Reporter ---
    print("\n=== CASE 4: Full Coverage & Zero Active Conflicts -> Expect 'reporter' ===")
    s4 = get_mock_state()
    s4["iteration_count"] = 1
    s4["claims"] = [
        c.model_copy(update={"epistemic_status": "OUTDATED"}) if c.claim_id == "C3"
        else c.model_copy(update={"epistemic_status": "VERIFIED"}) if c.claim_id == "C4"
        else c
        for c in s4["claims"]
    ]
    out4 = run_analysis(s4)
    s4_next = {**s4, **out4}
    route4 = route_after_analysis(s4_next)
    print(f"  iter: 1 -> {out4['iteration_count']} | gaps: {len(out4['gap_list'])} | route: {route4}")
    assert out4["gap_list"] == [], f"Expected empty gap_list, got {out4['gap_list']}"
    assert out4["iteration_count"] == 1, "iteration_count should not increment when no gaps exist!"
    assert route4 == "reporter", f"Expected route 'reporter', got '{route4}'"

    print("\nAll Phase 3B Analysis & Routing checks PASSED!")


if __name__ == "__main__":
    main()