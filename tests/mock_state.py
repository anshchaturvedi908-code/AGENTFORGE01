from state import ClaimRecord, ResearchState, SourceRecord, SubQuestion


def get_mock_state() -> ResearchState:
    """
    Returns a fresh ResearchState fixture with 5 SourceRecords and 6 ClaimRecords,
    including an intentional date conflict (C3 vs C4) and an outdated source (S1 / C5).
    """
    research_plan = [
        SubQuestion(
            sq_id="SQ1",
            question="What are the core compliance obligations for high-risk AI systems under the EU AI Act?",
            target_sources=["web", "academic"],
            status="completed",
        ),
        SubQuestion(
            sq_id="SQ2",
            question="When do the EU AI Act obligations for high-risk AI systems officially take full effect?",
            target_sources=["pdf", "web"],
            status="completed",
        ),
        SubQuestion(
            sq_id="SQ3",
            question="What are the maximum administrative fines for non-compliance with prohibited AI practices?",
            target_sources=["web", "academic"],
            status="completed",
        ),
    ]

    sources = [
        SourceRecord(
            source_id="S1",
            title="Legacy EU AI Regulatory Draft Briefing (2021)",
            url_or_path="uploads/eu_ai_draft_2021.pdf",
            source_type="pdf",
            authority_tier=2,
            published_date="2021-06-15",
            fetch_status="ok",
        ),
        SourceRecord(
            source_id="S2",
            title="Official Journal of the European Union — Regulation (EU) 2024/1689 (AI Act)",
            url_or_path="https://eur-lex.europa.eu/eli/reg/2024/1689/oj",
            source_type="web",
            authority_tier=1,
            published_date="2024-07-12",
            fetch_status="ok",
        ),
        SourceRecord(
            source_id="S3",
            title="Auditing High-Risk AI Compliance Under the Finalized EU AI Act",
            url_or_path="https://arxiv.org/abs/2501.04123",
            source_type="academic",
            authority_tier=1,
            published_date="2025-01-18",
            fetch_status="ok",
        ),
        SourceRecord(
            source_id="S4",
            title="Reuters: EU AI Act Enforcement Timeline and Penalty Structure Explained",
            url_or_path="https://www.reuters.com/technology/eu-ai-act-timeline-2025",
            source_type="web",
            authority_tier=2,
            published_date="2025-02-03",
            fetch_status="ok",
        ),
        SourceRecord(
            source_id="S5",
            title="TechPolicyWatch Blog: Rumored Delays to EU AI Act Enforcement",
            url_or_path="https://techpolicywatch.example.com/eu-ai-act-delays",
            source_type="web",
            authority_tier=3,
            published_date="2025-03-10",
            fetch_status="fallback_used",
        ),
    ]

    claims = [
        # Verified Claim 1 (Primary Law)
        ClaimRecord(
            claim_id="C1",
            sq_id="SQ1",
            statement="Providers of high-risk AI systems must establish and maintain a continuous risk management system throughout the AI lifecycle.",
            exact_quote="A risk management system shall be established, implemented, documented and maintained in relation to high-risk AI systems as a continuous iterative process planned and run throughout the entire lifecycle.",
            location="Article 9(1)-(2)",
            source_id="S2",
            epistemic_status="VERIFIED",
            contradicts_claim_ids=[],
            confidence=0.96,
        ),
        # Verified Claim 2 (Corroborated by Academic + Press)
        ClaimRecord(
            claim_id="C2",
            sq_id="SQ3",
            statement="Violations of prohibited AI practices carry administrative fines of up to 35 million EUR or 7% of total worldwide annual turnover, whichever is higher.",
            exact_quote="Non-compliance with the prohibition of the AI practices referred to in Article 5 shall be subject to administrative fines of up to 35 000 000 EUR or, if the offender is an undertaking, up to 7 % of its total worldwide annual turnover for the preceding financial year, whichever is higher.",
            location="Article 99(3)",
            source_id="S2",
            epistemic_status="VERIFIED",
            contradicts_claim_ids=[],
            confidence=0.98,
        ),
        # Intentional Date Conflict — Claim A (Outdated 2021 Draft PDF)
        ClaimRecord(
            claim_id="C3",
            sq_id="SQ2",
            statement="High-risk AI system obligations under the EU AI Act become fully enforceable in December 2024.",
            exact_quote="Under the proposed rollout schedule, full enforcement of high-risk AI system obligations is projected to take effect by December 2024.",
            location="Page 4",
            source_id="S1",
            epistemic_status="CONFLICTING",
            contradicts_claim_ids=["C4"],
            confidence=0.30,
        ),
        # Intentional Date Conflict — Claim B (Authoritative 2024 Official Journal)
        ClaimRecord(
            claim_id="C4",
            sq_id="SQ2",
            statement="General high-risk AI system obligations under the EU AI Act become fully applicable on August 2, 2026 (24 months after entry into force).",
            exact_quote="This Regulation shall apply from 2 August 2026, twenty-four months following its entry into force on 1 August 2024.",
            location="Article 113",
            source_id="S2",
            epistemic_status="CONFLICTING",
            contradicts_claim_ids=["C3"],
            confidence=0.95,
        ),
        # Outdated Claim (Superseded fine cap from 2021 draft PDF)
        ClaimRecord(
            claim_id="C5",
            sq_id="SQ3",
            statement="The maximum fine for prohibited AI practices is capped at 30 million EUR or 6% of global annual turnover.",
            exact_quote="The highest tier of administrative fines for prohibited practices is proposed at 30 million EUR or 6% of total worldwide annual turnover.",
            location="Page 9",
            source_id="S1",
            epistemic_status="OUTDATED",
            contradicts_claim_ids=["C2"],
            confidence=0.20,
        ),
        # Unverified Hypothesis (Single Tier-3 blog source, no primary corroboration)
        ClaimRecord(
            claim_id="C6",
            sq_id="SQ2",
            statement="The European Commission is expected to grant a blanket 12-month grace period extending high-risk enforcement to August 2027.",
            exact_quote="Industry insiders speculate that Brussels may quietly issue a blanket 12-month enforcement grace period pushing high-risk deadlines to August 2027.",
            location="Section: Rumored Grace Period",
            source_id="S5",
            epistemic_status="UNVERIFIED",
            contradicts_claim_ids=[],
            confidence=0.35,
        ),
    ]

    return {
        "user_query": "Analyze the EU AI Act high-risk compliance obligations, enforcement timeline, and penalty structure.",
        "uploaded_pdf_paths": ["uploads/eu_ai_draft_2021.pdf"],
        "research_plan": research_plan,
        "sources": sources,
        "claims": claims,
        "gap_list": [],
        "iteration_count": 1,
        "grounding_retries": 0,
        "hitl_conflict_resolution": None,
        "draft_report": "",
        "final_report": "",
        "eval_scorecard": {},
        "audit_events": [
            {
                "node": "discovery",
                "event": "fallback_used",
                "detail": "Primary search for SQ2 enforcement rumors returned 0 results; broadened query and retrieved S5.",
            }
        ],
    }


# Convenience instance for quick imports
MOCK_STATE: ResearchState = get_mock_state()