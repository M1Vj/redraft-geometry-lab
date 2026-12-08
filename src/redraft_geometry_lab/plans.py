"""Validate a prospective revision experiment; never certify generated prose."""
from .records import require, integer, nonempty, digest


def validate_plan(plan):
    require(isinstance(plan, dict) and plan.get("schema_version") == "1.0", "unsupported plan schema")
    digest(plan.get("source_sha256"), "source_sha256")
    nonempty(plan.get("source_family"), "source_family")
    source_length = integer(plan.get("source_length"), "source_length", 1)
    require(plan.get("rights_status") in ("synthetic", "public-domain", "licensed", "owner-cleared"), "explicit source rights required")
    require(plan.get("detector_blind_review") is True, "primary quality review must be detector-blind")
    require(plan.get("geometry_role") == "measurement-only", "v1 geometry cannot be an optimization or acceptance target")
    claims = plan.get("claims")
    require(isinstance(claims, list) and len(claims) > 0, "at least one source-backed claim required")
    ids = []
    for c in claims:
        require(isinstance(c, dict), "claim must be an object")
        ids.append(nonempty(c.get("id"), "claim.id"))
        nonempty(c.get("proposition"), "claim.proposition")
        require(type(c.get("required")) is bool, "claim.required must be explicit boolean")
        span = c.get("source_span")
        require(isinstance(span, list) and len(span) == 2, "source_span must contain two offsets")
        integer(span[0], "span start"); integer(span[1], "span end", 1)
        require(span[1] > span[0] and span[1] <= source_length, "source_span must be nonempty and within source_length")
        for field in ("qualifiers", "protected_literals"):
            require(isinstance(c.get(field), list) and all(isinstance(x, str) and x for x in c[field]), f"claim.{field} must be a list of nonempty strings")
    require(len(ids) == len(set(ids)), "duplicate claim IDs")
    require(any(c["required"] for c in claims), "at least one required claim needed")
    order = plan.get("discourse_order")
    require(isinstance(order, list) and len(order) == len(ids) and all(isinstance(x, str) for x in order) and set(order) == set(ids), "discourse_order must include every claim exactly once")
    dependencies = plan.get("precedence_constraints")
    require(isinstance(dependencies, list), "precedence_constraints must be explicit")
    positions = {claim_id: i for i, claim_id in enumerate(order)}
    for edge in dependencies:
        require(isinstance(edge, list) and len(edge) == 2 and all(isinstance(x, str) and x in positions for x in edge), "invalid claim precedence edge")
        require(positions[edge[0]] < positions[edge[1]], "discourse_order violates a claim dependency")
    arms = plan.get("arms")
    require(isinstance(arms, list) and len(arms) >= 2, "at least two comparison arms required")
    names, budgets = [], []
    for arm in arms:
        require(isinstance(arm, dict), "arm must be an object")
        names.append(nonempty(arm.get("id"), "arm.id"))
        for field in ("model", "model_revision", "prompt_revision", "sampler_revision"):
            nonempty(arm.get(field), f"arm.{field}")
        require(arm["model_revision"] not in ("main", "latest", "master"), "model revision must be pinned")
        budgets.append((integer(arm.get("max_calls_per_family"), "max calls", 1), integer(arm.get("max_generated_tokens_per_family"), "max tokens", 1)))
    require(len(names) == len(set(names)), "duplicate arm IDs")
    require(len(set(budgets)) == 1, "arms must have matched declared generation budgets")
    review = plan.get("review_requirements")
    require(isinstance(review, list) and all(isinstance(x, str) for x in review) and {"output_support", "required_source_coverage", "readability", "correction_burden"}.issubset(review), "bidirectional fidelity and readability review required")
    return {"valid_contract": True, "claims": len(claims), "arms": len(arms), "execution_authorized": False, "interpretation": "Prospective schema checks only; source claims, rights, spending, model execution, semantic validity and outcomes are not verified."}


def preservation_prompt(plan):
    validate_plan(plan)
    lines = ["Revise the supplied passage for clarity and natural, complete prose.",
             "Preserve every required claim, uncertainty, negation, attribution, quantity, unit, comparison direction and conclusion.",
             "Do not add facts, remove warranted qualifications, fabricate citations, or optimize detector scores.",
             "Rearrange only when dependencies and meaning remain intact. Keep protected literals exact.",
             "If a faithful edit is not possible, return a failure explanation rather than inventing content.",
             "SOURCE-BACKED CLAIM PLAN (requires independent review; not a substitute for the complete source):"]
    by_id = {c["id"]: c for c in plan["claims"]}
    for claim_id in plan["discourse_order"]:
        c = by_id[claim_id]
        lines.append(f"{c['id']} | required={c['required']} | {c['proposition']} | qualifiers={c['qualifiers']} | protected={c['protected_literals']}")
    lines.append("The complete source passage must be supplied separately; no source text is reconstructed from embeddings.")
    return "\n".join(lines)
