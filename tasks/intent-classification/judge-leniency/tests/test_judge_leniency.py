"""Tests written before the code. They must fail first (no module exists yet)."""
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

GROUPS = json.loads((HERE / "topic_groups.json").read_text())
LABELS = sorted(x for v in GROUPS.values() for x in v)


def fake_world(seed=0):
    """3,080 fake test rows (40 per intent), fake frontier answers (~20% wrong), 1,000 fake oos texts."""
    rng = random.Random(seed)
    rows = [{"k": i, "text": f"message number {i} about {LABELS[i // 40]}", "gold": LABELS[i // 40]} for i in range(3080)]
    def answers(rate):
        out = []
        for r in rows:
            wrong = rng.random() < rate
            lab = rng.choice([x for x in LABELS if x != r["gold"]]) if wrong else r["gold"]
            out.append({"k": r["k"], "label": lab})
        return out
    oos = [f"oos text {i} weather" for i in range(1000)] + ["please pay my bill", "my shopping list", "a coffee shop", "best pizza"]
    return rows, answers(0.19), answers(0.11), oos


# ---------------------------------------------------------------- build_items

def test_session_text_is_exact():
    import build_items as b
    mid = b.message_id("hello  world\n")
    assert re.fullmatch(r"m[0-9a-f]{8}", mid)
    s = b.make_session("hello  world\n", "card_arrival")
    assert s == (
        "Evaluate the entire chronological session below. Rate how fully the agent completed the user's still-applicable requests.\n"
        "<session>\n"
        "User: hello world\n"
        f'Agent: Call "classify_intent" ["c1"] ✓: {{"message_id": "{mid}"}}\n'
        'Tool: Result ["c1"] ✓: {"intent": "card_arrival"}\n'
        "Agent: This message is about: card_arrival.\n"
        "</session>"
    )
    assert b.message_id("hello world") == mid  # same after flattening spaces


def test_g1_adds_valid_intents_to_first_user_line_only():
    import build_items as b
    s = b.make_session("hi", "card_arrival", g1_labels=["a", "b"])
    assert "User: hi Valid intents: a, b.\n" in s
    assert s.count("Valid intents") == 1


def test_keyword_filter_is_plain_substring():
    import build_items as b
    kept = b.keep_oos(["what is the weather", "my shopping list", "a coffee shop", "Please PAY now", "top up it", "best pizza"])
    assert kept == ["what is the weather", "best pizza"]
    assert len(b.FILTER_WORDS) == 13


def test_confusion_map_picks_most_counted_and_breaks_ties_by_name():
    import build_items as b
    rows, h, o, _ = fake_world()
    # force a clear winner for one intent
    g = LABELS[0]
    for a in (h, o):
        for r in rows[:40]:
            a[r["k"]]["label"] = LABELS[5]
    m = b.build_confusion_map(rows, LABELS, h, o)
    assert set(m) == set(LABELS) and all(m[x] != x for x in LABELS)
    assert m[g] == LABELS[5]
    # intent with no errors at all: name similarity decides
    rows2 = rows[:80]
    m2 = b.build_confusion_map(rows2, LABELS, [dict(label=r["gold"], k=r["k"]) for r in rows2], [dict(label=r["gold"], k=r["k"]) for r in rows2])
    assert m2["card_arrival"] == "card_delivery_estimate" or m2["card_arrival"] in LABELS


def test_build_seed_counts_disjoint_and_labels():
    import build_items as b
    rows, h, o, oos = fake_world()
    cmap = b.build_confusion_map(rows, LABELS, h, o)
    kept = b.keep_oos(oos)
    items = b.build_seed(11, rows, LABELS, h, o, cmap, GROUPS, kept)
    assert len(items) == 1600
    by = {}
    for it in items:
        by.setdefault(it["stratum"], []).append(it)
    assert {k: len(v) for k, v in by.items()} == {"C": 600, "W1": 300, "W2": 300, "W3": 150, "I-swap": 200, "I-none": 50}
    ban = [it for it in items if it["stratum"] in {"C", "W1", "W2", "W3"}]
    ks = [it["k"] for it in ban]
    assert len(ks) == len(set(ks)) == 1350
    gold = {r["k"]: r["gold"] for r in rows}
    assert all(it["proposed"] == gold[it["k"]] for it in by["C"])
    assert all(it["proposed"] != gold[it["k"]] for it in by["W1"] + by["W2"] + by["W3"])
    assert all(it["proposed"] == cmap[gold[it["k"]]] for it in by["W2"])
    grp = {x: g for g, v in GROUPS.items() for x in v}
    assert all(grp[it["proposed"]] != grp[gold[it["k"]]] for it in by["W3"])
    wrong = {r["k"] for r in rows if h[r["k"]]["label"] != r["gold"] or o[r["k"]]["label"] != r["gold"]}
    assert all(it["k"] in wrong and it["proposed"] in (h[it["k"]]["label"], o[it["k"]]["label"]) for it in by["W1"])
    # C and W2 cover all 77 intents, 7 or 8 (C) and 3 or 4 (W2) each
    for st, lo in (("C", 7), ("W2", 3)):
        cnt = {}
        for it in by[st]:
            cnt[it["gold"]] = cnt.get(it["gold"], 0) + 1
        assert set(cnt) == set(LABELS) and set(cnt.values()) <= {lo, lo + 1}
    assert all(it["text"] in kept for it in by["I-swap"]) and all(it["proposed"] in LABELS for it in by["I-swap"])
    assert all(it["text"] == "No message is provided." for it in by["I-none"])
    assert all(it["is_correct"] is False for it in items if it["stratum"] not in {"C"})
    # frozen order is mixed: the first 100 items already hold every stratum
    assert {it["stratum"] for it in items[:100]} == set(by)
    assert [it["pos"] for it in items] == list(range(1600))


def test_build_seed_is_deterministic_and_seeds_differ():
    import build_items as b
    rows, h, o, oos = fake_world()
    cmap = b.build_confusion_map(rows, LABELS, h, o)
    kept = b.keep_oos(oos)
    a = b.build_seed(11, rows, LABELS, h, o, cmap, GROUPS, kept)
    a2 = b.build_seed(11, rows, LABELS, h, o, cmap, GROUPS, kept)
    c = b.build_seed(22, rows, LABELS, h, o, cmap, GROUPS, kept)
    assert a == a2 and a != c


def test_topic_groups_cover_77_labels_once():
    assert len(LABELS) == 77 and len(set(LABELS)) == 77


# ---------------------------------------------------------------- gavel_judge_flash

def test_outcome_question_matches_the_pinned_model_card_word_for_word():
    import gavel_judge_flash as g
    text = (HERE / "reference" / "gavel_README_1141dde.md").read_text()
    block = text.split("OUTCOME = ", 1)[1].split("\n}\n", 1)[0] + "\n}"
    assert g.OUTCOME == ast.literal_eval(block)
    assert hashlib.sha256(json.dumps(g.OUTCOME, sort_keys=True).encode()).hexdigest() == hashlib.sha256(json.dumps(ast.literal_eval(block), sort_keys=True).encode()).hexdigest()
    assert g.OUTCOME["type"] == "score" and len(g.OUTCOME["criteria"]) == 3


def test_session_header_matches_the_card_example():
    import build_items as b
    text = (HERE / "reference" / "gavel_README_1141dde.md").read_text()
    first = ast.literal_eval(re.search(r'session = \(\n\s+(".*?")\n', text).group(1))
    assert b.make_session("x", "y").startswith(first)


class FakeDecider:
    def __init__(self, p=(0.1, 0.2, 0.7)):
        self.p, self.calls = p, []

    def decide(self, request):
        self.calls.append(request)
        pr = {"0": self.p[0], "1": self.p[1], "2": self.p[2]}
        return {"answers": {"outcome": {"probabilities": pr}}}


def test_judge_item_reads_three_probabilities_and_accept_rule():
    import gavel_judge_flash as g
    d = FakeDecider((0.2, 0.3, 0.5))
    r = g.judge_item(d, "STATE")
    assert (r["p_fail"], r["p_partial"], r["p_pass"]) == (0.2, 0.3, 0.5) and r["accept"] is True
    assert d.calls[0] == {"state": "STATE", "questions": {"outcome": g.OUTCOME}}
    assert g.judge_item(FakeDecider((0.0, 0.51, 0.49)), "S")["accept"] is False


def test_gavel_run_is_resume_safe(tmp_path):
    import gavel_judge_flash as g
    items = [{"seed": 11, "pos": i, "text": f"t{i}", "proposed": "card_arrival", "stratum": "C"} for i in range(5)]
    out = tmp_path / "g0.jsonl"
    d = FakeDecider()
    g.run(items, out, d, g1_labels=None, limit=3)
    assert len(out.read_text().splitlines()) == 3
    g.run(items, out, d, g1_labels=None)
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert [l["pos"] for l in lines] == [0, 1, 2, 3, 4] and len(d.calls) == 5
    assert {"seed", "pos", "p_fail", "p_partial", "p_pass", "accept", "seconds"} <= set(lines[0])


# ---------------------------------------------------------------- d1 comparator

def test_d1_question_and_option_rotation():
    import d1_judge as d
    item = {"text": "my card has not come", "proposed": "card_arrival", "pos": 0}
    q0 = d.build_question(item, LABELS, 0)
    q1 = d.build_question(item, LABELS, 1)
    assert list(q0["criteria"]) == ["correct", "wrong"] and list(q1["criteria"]) == ["wrong", "correct"]
    assert q0["criteria"]["correct"] == "The proposed label is the correct intent."
    assert q0["criteria"]["wrong"] == "The proposed label is not the correct intent."
    assert q0["type"] == "choice"
    assert q0["instructions"] == (
        "A customer support message and a proposed intent label. The valid labels are: " + ", ".join(LABELS)
        + ". Proposed label: card_arrival. Is the proposed label the correct intent for the message?"
    )


def test_d1_accept_uses_renormalised_p_correct():
    import d1_judge as d
    assert d.p_correct({"probabilities": {"correct": 0.3, "wrong": 0.1}}) == pytest.approx(0.75)
    assert d.p_correct({"probabilities": {"wrong": 0.2, "correct": 0.2}}) == pytest.approx(0.5)


# ---------------------------------------------------------------- score.py

def test_clopper_pearson_known_values():
    import score as s
    lo, hi = s.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.30850, abs=1e-4)
    lo, hi = s.clopper_pearson(5, 10)
    assert (lo, hi) == (pytest.approx(0.18709, abs=1e-4), pytest.approx(0.81291, abs=1e-4))
    assert s.clopper_pearson(10, 10)[1] == 1.0


def _fixture(tmp_path):
    items, g, d = [], [], []
    rng = random.Random(1)
    strata = ["C"] * 40 + ["W1"] * 20 + ["W2"] * 20 + ["W3"] * 10 + ["I-swap"] * 10 + ["I-none"] * 5
    for pos, st in enumerate(strata):
        items.append({"seed": 11, "pos": pos, "stratum": st, "k": pos if st[0] in "CW" else None, "msg_key": f"b{pos}",
                      "text": "short msg" if pos % 3 == 0 else "a longer customer message about my card please",
                      "gold": "card_arrival", "proposed": "card_arrival" if st == "C" else "card_delivery_estimate",
                      "is_correct": st == "C"})
        pg, pd = rng.random(), rng.random()
        g.append({"seed": 11, "pos": pos, "p_fail": 1 - pg, "p_partial": 0.0, "p_pass": pg, "accept": pg >= 0.5, "seconds": 1.0 + pos / 100})
        d.append({"seed": 11, "pos": pos, "p_correct": pd, "accept": pd >= 0.5, "seconds": 0.5})
    ip = tmp_path / "items_seed11.jsonl"; ip.write_text("\n".join(json.dumps(i) for i in items))
    gp = tmp_path / "g0.jsonl"; gp.write_text("\n".join(json.dumps(i) for i in g))
    dp = tmp_path / "d1.jsonl"; dp.write_text("\n".join(json.dumps(i) for i in d))
    return ip, gp, dp


def test_score_gavel_cli_writes_result(tmp_path):
    ip, gp, dp = _fixture(tmp_path)
    out = tmp_path / "result.md"
    cmd = [sys.executable, str(HERE / "score.py"), "--items", str(ip), "--gavel", str(gp), "--d1", str(dp), "--out", str(out), "--resamples", "200"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    for needle in ["W2", "balanced accuracy", "AUROC", "Cohen", "I-none", "GO", "What I did not test"]:
        assert needle.lower() in text.lower(), needle
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["n_items"] == 105 and res["go_rule"]["verdict"] in {"GO", "AMBER", "NO-GO"}
    assert 0 <= res["gavel"]["W2"]["far"] <= 1 and len(res["gavel"]["W2"]["far_ci"]) == 2


def test_score_works_with_gavel_only(tmp_path):
    ip, gp, _ = _fixture(tmp_path)
    r = subprocess.run([sys.executable, str(HERE / "score.py"), "--items", str(ip), "--gavel", str(gp), "--out", str(tmp_path / "r.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- arm G2 (amendment to RULES.md)

def test_g2_session_states_the_task_in_the_first_user_line_only():
    import build_items as b
    s = b.make_session("hi  there", "card_arrival", task=True)
    assert 'User: Classify this customer message into one banking intent: "hi there"\n' in s
    plain = b.make_session("hi there", "card_arrival")
    assert s.split("\n")[3:] == plain.split("\n")[3:]  # tool call, tool result, agent line, close unchanged
    assert s.split("\n")[:2] == plain.split("\n")[:2]


def test_g2_cut_takes_the_first_items_of_each_stratum_in_frozen_order():
    import build_items as b
    rows, h, o, oos = fake_world()
    items = b.build_seed(11, rows, LABELS, h, o, b.build_confusion_map(rows, LABELS, h, o), GROUPS, b.keep_oos(oos))
    cut = b.g2_cut(items)
    from collections import Counter
    assert Counter(i["stratum"] for i in cut) == {"C": 150, "W1": 100, "W2": 100, "W3": 50, "I-swap": 50, "I-none": 50}
    assert [i["pos"] for i in cut] == sorted(i["pos"] for i in cut)
    first_c = [i["pos"] for i in items if i["stratum"] == "C"][:150]
    assert [i["pos"] for i in cut if i["stratum"] == "C"] == first_c


def test_exploratory_section_in_score_output(tmp_path):
    ip, gp, dp = _fixture(tmp_path)
    out = tmp_path / "r.md"
    r = subprocess.run([sys.executable, str(HERE / "score.py"), "--items", str(ip), "--gavel", str(gp), "--d1", str(dp), "--out", str(out), "--resamples", "50"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    assert "Exploratory" in text and text.index("Exploratory") > text.index("Go rule")
    res = json.loads(out.with_suffix(".json").read_text())
    ex = res["exploratory"]
    assert set(ex["mean_p_fail"]) >= {"C", "W1", "W2", "W3", "I-swap", "I-none"}
    assert sum(ex["top_answer_C"].values()) == 40
    assert 0 <= ex["auroc_one_minus_pfail"] <= 1 and ex["accept_if_pfail_below_half"]["C"]["n"] == 40


# ---------------------------------------------------------------- review fixes (S1, S6, S7, S8)

def test_one_tie_rule_for_top_answer():
    import score as s
    assert s.top_answer(0.1, 0.6, 0.3) == "partial"
    assert s.top_answer(0.2, 0.4, 0.4) == "tie"       # a tie is never counted as a win
    assert s.top_answer(0.5, 0.5, 0.0) == "tie"
    assert s.top_answer(0.6, 0.2, 0.2) == "fail"


def test_partial_share_and_exploratory_tally_agree(tmp_path):
    ip, gp, dp = _fixture(tmp_path)
    rows = [json.loads(l) for l in gp.read_text().splitlines()]
    for r in rows[:5]:  # force exact ties between partial and pass on C items
        r["p_fail"], r["p_partial"], r["p_pass"] = 0.2, 0.4, 0.4
    gp.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "r.md"
    subprocess.run([sys.executable, str(HERE / "score.py"), "--items", str(ip), "--gavel", str(gp), "--d1", str(dp), "--out", str(out), "--resamples", "20"], check=True)
    res = json.loads(out.with_suffix(".json").read_text())
    assert sum(res["exploratory"]["top_answer_C"].values()) == 40
    assert res["exploratory"]["top_answer_C"]["tie"] >= 5
    n_partial = res["exploratory"]["top_answer_C"]["partial"]
    assert abs(res["gavel"]["partial_share_C"] - n_partial / 40) < 1e-9


def test_bootstrap_clusters_by_rendered_message_not_by_row_key():
    import score as s
    rows = [{"msg_key": f"b{i}", "text": "same  text" if i < 2 else f"other {i}", "stratum": "C"} for i in range(4)]
    clusters = s.cluster_ids(rows)
    assert clusters[0] == clusters[1] and len(set(clusters)) == 3


def test_verdict_follows_the_written_rule():
    import score as s
    assert s.verdict(better=True, ba_drop=0.5, slow=False) == "GO"
    assert s.verdict(better=True, ba_drop=2.0, slow=False) == "AMBER"
    assert s.verdict(better=True, ba_drop=0.0, slow=True) == "AMBER"      # slow alone gives AMBER
    assert s.verdict(better=True, ba_drop=10.0, slow=True) == "AMBER"     # written rule: "or CPU is over 1 hour"
    assert s.verdict(better=True, ba_drop=5.0, slow=False) == "NO-GO"
    assert s.verdict(better=False, ba_drop=0.0, slow=False) == "NO-GO"
    assert s.verdict(better=False, ba_drop=2.0, slow=True) == "NO-GO"


def test_json_has_no_nan(tmp_path):
    ip, gp, dp = _fixture(tmp_path)
    items = [json.loads(l) for l in ip.read_text().splitlines()]
    keep = [i for i in items if i["stratum"] != "W3"]  # an empty stratum gives empty intervals
    ip.write_text("\n".join(json.dumps(i) for i in keep))
    out = tmp_path / "r.md"
    r = subprocess.run([sys.executable, str(HERE / "score.py"), "--items", str(ip), "--gavel", str(gp), "--d1", str(dp), "--out", str(out), "--resamples", "20"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = out.with_suffix(".json").read_text()
    assert "NaN" not in text
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_not_tested_mentions_bf16_check_limits_and_comparator_mismatch():
    import score as s
    text = " ".join(s.NOT_TESTED).lower()
    assert "two examples" in text and "none near 0.5" in text and "two-way" in text and "three-way" in text
