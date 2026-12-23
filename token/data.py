"""Data for token-level support prediction on WiCE.

WiCE's annotation protocol (Kamoi et al., 2023, Appendix B): a subclaim is SUPPORTED when no token is
highlighted, NOT-SUPPORTED when every token is highlighted, and PARTIALLY-SUPPORTED otherwise; the
released files data/non_supported_tokens/*.jsonl carry the highlighted tokens of the partially
supported subclaims with high inter-annotator agreement (374 / 124 / 105 in train / dev / test).

So every training subclaim has token labels:
    supported          -> all tokens supported
    partially_support  -> the annotated highlight (when the subclaim is in the files)
    not_supported      -> every token non-supported (by the protocol's definition)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pivot"))
from common import evidence_texts, load_all  # noqa: E402
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

NSD = ACLOT + "/data/wice/data/non_supported_tokens"
TOKEN = re.compile(r"\w+|[^\w\s]")


def load_annotations():
    out, stats = {}, {"exact_tokenization": 0, "aligned_by_char": 0, "aligned_same_characters": 0, "failed": 0}
    for split in ("train", "dev", "test"):
        with open(os.path.join(NSD, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(r["claim"])]
                flags = [bool(x) for x in r["non_supported_spans"]]
                if [t for t, _, _ in toks] == r["claim_tokens"]:
                    lab = [float(x) for x in flags]
                    stats["exact_tokenization"] += 1
                else:  # same text, different tokenizer: map the highlight through character offsets
                    spans, pos = [], 0
                    for t, x in zip(r["claim_tokens"], flags):
                        k = r["claim"].find(t, pos)
                        if k < 0:
                            raise ValueError(f"non_supported_tokens/{split}: WiCE token {t!r} not found in {r['claim']!r}")
                        spans.append((k, k + len(t), x))
                        pos = k + len(t)
                    # one of our tokens is non-supported when it overlaps a highlighted WiCE token (12-01 version
                    # tested `b >= e` instead of `b <= s` here, which flagged every token after a highlighted one)
                    lab = [float(any(x and min(e, b) > max(s, s_) for s_, b, x in spans)) for _, s, e in toks]
                    # check at the character level: the highlighted characters must coincide (a highlighted WiCE
                    # token may consist of whitespace only, which our tokenizer does not cover: one subclaim in dev)
                    covered = {c for _, s, e in toks for c in range(s, e)}
                    ours = {c for (t, s, e), v in zip(toks, lab) if v for c in range(s, e)}
                    theirs = {c for (s_, b, x) in spans if x for c in range(s_, b)}
                    stats["aligned_by_char"] += 1
                    stats["aligned_same_characters"] += ours == theirs & covered
                    if ours != theirs & covered or not all(r["claim"][c].isspace() for c in theirs - covered):
                        raise ValueError(f"non_supported_tokens/{split}: highlight mapped onto different characters: {r['claim']!r}")
                if lab is not None:
                    out[r["meta"]["id"]] = lab
    return out, stats


def build_examples():
    """One dict per subclaim (train + dev + test) with claim tokens, token labels and candidate pools."""
    exs = load_all()
    texts = evidence_texts()
    ann, stats = load_annotations()
    items = []
    for ex in exs:
        claim, ev = texts[ex["id"]]
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(claim)]
        lab = ex["label"]                                   # 0 not_supported, 1 partially, 2 supported
        toklab = [0.0] * len(toks) if lab == 2 else [1.0] * len(toks) if lab == 0 else ann.get(ex["id"])
        items.append({"i": ex["i"], "id": ex["id"], "split": ex["split"], "label": lab, "claim": claim, "ev": ev,
                      "tok_start": [s for _, s, _ in toks], "tok_end": [e for _, _, e in toks],
                      "tokens": [t for t, _, _ in toks], "toklab": toklab, "pools": ex["pools"], "gold": ex["gold"]})
    return items, stats


# ----------------------------------------------------------------------------- counterfactual token augmentation
# A supported subclaim is turned into a partially supported one by replacing one entity mention (or
# number) with another one from the same document.  The inserted tokens are, by construction, the only
# non-supported tokens: they do not occur in the gold evidence.  Real non-support is more varied than
# entity swaps, so this only adds training signal for the notion "token not grounded in the evidence".
MENTION = re.compile(r"[A-Z][A-Za-z0-9'\.\-]*(?:\s+[A-Z][A-Za-z0-9'\.\-]*)*")
NUMBER = re.compile(r"(?<!\w)\d[\d,]*(?:\.\d+)?(?!\w)")


def _mentions(text, stop):
    out = []
    for m in MENTION.finditer(text):
        tok = m.group(0).rstrip(".")
        if tok.split()[0].lower() in stop or len(tok.split()[0]) < 3:
            continue
        out.append((tok, m.start(), m.end()))
    return out


AUG_STOP = set("""the a an in on at it its it's he she his her they their this that these those i we you my our but and or if
when while after before during as of for to from with by according however also although though since then there
here what which who whom whose how why where monday tuesday wednesday thursday friday saturday sunday january
february march april may june july august september october november december new old first second third last next
one two three four five six seven eight nine ten hundred thousand million week weeks year years day days season
game games team teams album albums film films song songs city state country university school county district
president ceo ceos dr mr mrs ms jr sr prof sen gov rep st mt ft no more less than over under about""".split())
CHROME = set("""title published datetime author collected internet archive view all data sets skip search sign menu home page click
share email twitter facebook comments comment read more next previous image photo caption source copyright privacy cookie login log
subscribe follow related topics tags category categories posted updated pm am est utc gmt rss feed newsletter download print report
reply likes register order nav footer header advertisement sponsored contents navigation links options settings help contact about
terms policy logo site web online edit posts user users named name names""".split())


def _good_entity(mention, stop):
    toks = mention.split()
    if any(t.lower() in CHROME or t.lower() in stop for t in toks):
        return False
    if all(t.isupper() for t in toks) and len(toks[0]) > 4:         # ALL-CAPS page furniture
        return False
    return any(ch.isalpha() for ch in toks[0])


def counterfactuals(it, stop, max_n=2):
    """Entity / number swaps of a supported training subclaim with exact token labels."""
    claim, ev = it["claim"], it["ev"]
    gold_text = " ".join(ev[p] for p in it["gold"][0])
    gold = " " + re.sub(r"[^a-z0-9 ]+", " ", gold_text.lower()) + " "
    pool = it["pools"].get("O", it["pools"]["R"])

    def in_gold(text):
        return any((" " + re.sub(r"[^a-z0-9]", "", t.lower()) + " ") in gold for t in text.split() if re.sub(r"[^a-z0-9]", "", t.lower()))

    claim_words = set(w.lower() for w in claim.split())
    near = list(dict.fromkeys(t for p in pool for t, _, _ in _mentions(ev[p], stop) if _good_entity(t, stop)))
    far = list(dict.fromkeys(t for e in ev for t, _, _ in _mentions(e, stop) if _good_entity(t, stop)))
    swaps = []
    for target, s_, e_ in _mentions(claim, stop):
        if not _good_entity(target, stop) or len(target) < 3 or target not in gold_text:
            continue                                              # the replaced entity must be what the evidence talks about
        cands = [r for r in near + far if r not in claim and r.lower() not in claim_words
                 and len(r.split()) == len(target.split())
                 and not set(w.lower().strip(".,'") for w in r.split()) & set(w.lower().strip(".,'") for w in target.split())
                 and not in_gold(r)]
        cands = list(dict.fromkeys(cands))
        for r in cands[:max_n]:
            swaps.append((s_, e_, r))
    for num in NUMBER.findall(claim)[:1]:
        if len(num.replace(",", "").split(".")[0]) < 2 or num not in gold_text:
            continue
        k = claim.find(num)
        n_int = int(num.replace(",", "")) if num.replace(",", "").isdigit() else None
        reps = [r for r in NUMBER.findall(gold_text) + [str(n_int + 7) if n_int else ""] if r and r != num and (" " + r + " ") not in gold]
        if reps:
            swaps.append((k, k + len(num), reps[0]))
    out = []
    for j, (s_, e_, rep) in enumerate(swaps[:max_n]):
        new = claim[:s_] + rep + claim[e_:]
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(new)]
        span = (s_, s_ + len(rep))
        lab = [float(min(e, span[1]) - max(s, span[0]) > 0) for _, s, e in toks]
        if 0 < sum(lab) < len(lab):
            out.append({"i": -1 - j, "id": f"{it['id']}-aug{j}", "split": "train", "label": 1, "claim": new, "ev": ev,
                        "tok_start": [s for _, s, _ in toks], "tok_end": [e for _, _, e in toks], "tokens": [t for t, _, _ in toks],
                        "toklab": lab, "pools": it["pools"], "gold": None, "augmented": True, "source": it["id"]})
    return out


def augment(items, max_n=2):
    """Counterfactual versions of the supported training subclaims (label: partially supported)."""
    out = []
    for it in items:
        if it["split"] == "train" and it["label"] == 2 and it["gold"] and it["gold"][0]:
            out += counterfactuals(it, AUG_STOP, max_n)
    return out


def premise_train(it):
    """Training evidence: oracle pool (gold inside) for supported / partially supported, BM25 pool otherwise."""
    pool = it["pools"]["O" if (it["label"] in (1, 2) and "O" in it["pools"]) else "R"]
    return " ".join(it["ev"][p] for p in sorted(pool))


def premise_eval(it, protocol):
    pool = it["pools"]["O" if (protocol == "O" and "O" in it["pools"]) else "R"]
    return " ".join(it["ev"][p] for p in sorted(pool))
