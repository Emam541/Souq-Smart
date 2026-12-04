"""Evaluation: 10 budget+need -> expected best-value product cases, price-claim audit, cache latency check.

Ground truth was labelled by hand from the catalog (what a sensible shopper would pick) BEFORE running;
`acceptable` lists products with near-equal value that we also count as correct (reported separately from strict).
"""
import re
import time

from .agent import ShopperAgent
from .nlu import parse_query
from .catalog import Catalog

# (query, expected_id, acceptable_ids)
CASES = [
    ("best phone under 8000 EGP", "PH-015", ["PH-002"]),                                     # Infinix Hot 50 | Galaxy A16
    ("I need a phone under 12k with good battery", "PH-016", ["PH-007", "PH-003"]),          # Infinix Note 40 Pro | Redmi Note 14 | A26
    ("5G phone under 20000 EGP", "PH-009", ["PH-008"]),                                      # Poco X7 Pro | Note 14 Pro
    ("Samsung phone under 30000 EGP", "PH-004", ["PH-003"]),                                 # A56 | A26
    ("laptop under 30000 EGP", "LP-013", ["LP-002", "LP-006"]),                              # Vivobook 15 i5 | IdeaPad i5 | HP i5
    ("gaming laptop under 45000", "LP-003", ["LP-007"]),                                     # LOQ | Victus
    ("laptop under 22k", "LP-016", ["LP-005", "LP-001", "LP-012"]),                         # Aspire 3 R5 | HP i3 | IdeaPad i3 | Vivobook Go
    ("noise cancelling headphones under 3000", "HP-001", ["HP-010", "HP-018", "HP-003"]),    # Q20i | Redmi Pro | T300 | P30i
    ("noise cancelling headphones under 6000", "HP-006", ["HP-002"]),                        # JBL Tune 770NC | Q30
    ("عايز موبايل سامسونج في حدود ١٥ ألف جنيه", "PH-003", ["PH-002"]),                       # A26 5G | A16
]


def run(agent: ShopperAgent | None = None, verbose=True):
    if agent is None:
        from .live import LiveSearch, SerpApiProvider
        agent = ShopperAgent(live=LiveSearch(provider=SerpApiProvider(api_key="")), llm=False)
    rows, bad_price_claims = [], 0
    for i, (q, exp, acc) in enumerate(CASES, 1):
        agent.cache.clear()
        res = agent.chat(f"eval-{i}", q)                      # cold (miss)
        pick = res["cards"][0]["id"] if res["cards"] else None
        res2 = agent.chat(f"eval-{i}b", q)                    # warm (hit) in a fresh session
        bad_price_claims += len(res["price_violations"]) + len(res2["price_violations"])
        rows.append({"case": i, "query": q, "expected": exp, "got": pick, "strict": pick == exp,
                     "acceptable": pick in [exp] + acc, "cold_ms": res["latency_ms"], "warm_ms": res2["latency_ms"],
                     "warm_hit": res2["cache_hit"], "violations": res["price_violations"] + res2["price_violations"]})
    # independent price audit: every "<n> EGP" in replies must match catalog offer prices
    cat = Catalog()
    valid = {float(o["price_egp"]) for p in cat.items for o in p["offers"]}
    audit_bad = 0
    for i, (q, _, _) in enumerate(CASES, 1):
        user_budget = parse_query(q)["budget"]
        for m in agent.sessions.load(f"eval-{i}")["history"]:
            if m["role"] == "assistant":
                for n, _, _ in re.findall(r"(\d[\d,]*)(\s*)(EGP|جنيه)", m["content"]):
                    v = float(n.replace(",", ""))
                    if v not in valid and v != user_budget:
                        audit_bad += 1
    summary = {
        "strict_correct": sum(r["strict"] for r in rows), "acceptable_correct": sum(r["acceptable"] for r in rows),
        "total": len(rows), "guardrail_violations": bad_price_claims, "audit_unmatched_prices": audit_bad,
        "max_warm_ms": max(r["warm_ms"] for r in rows), "avg_warm_ms": round(sum(r["warm_ms"] for r in rows) / len(rows), 3),
        "avg_cold_ms": round(sum(r["cold_ms"] for r in rows) / len(rows), 3), "all_warm_hits": all(r["warm_hit"] for r in rows),
    }
    if verbose:
        for r in rows:
            print(f"{r['case']:>2} {'OK ' if r['acceptable'] else 'FAIL'} {'(strict)' if r['strict'] else '        '} exp={r['expected']} got={r['got']}  {r['query'][:50]}")
        print(summary)
    return rows, summary
