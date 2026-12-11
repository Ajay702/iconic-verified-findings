import os
import unittest

from _path import ENGINE  # noqa: F401

from flagcap.bm25 import BM25
from flagcap.check import EvidenceCheck
from flagcap.data import DEFAULT_DIR, Document, Requirement, load
from flagcap.findings import Candidate, baseline, select, summarise
from flagcap.linear import BinaryLR, SoftmaxLR
from flagcap.metrics import average_precision, precision_recall_at_k, wilson
from flagcap.text import ngram_strings, tokens

HAVE_DATA = os.path.exists(os.path.join(DEFAULT_DIR, "dev.json"))


class Text(unittest.TestCase):
    def test_negation_scope(self):
        g = ngram_strings("The Recipient shall not disclose, except to advisors")
        self.assertIn("NEG_disclose", g)
        self.assertIn("shall_not", g)
        self.assertIn("NEG_except", g)  # scope runs four tokens past the negator
        self.assertNotIn("NEG_to", ngram_strings("not one two three four. to"))

    def test_curly_apostrophe(self):
        self.assertEqual(tokens("Party’s"), ["party's"])


class Linear(unittest.TestCase):
    def _toy(self):
        X = [{1: 1.0}, {2: 1.0}] * 50
        y = [1, 0] * 50
        return X, y

    def test_binary_learns_separable_problem(self):
        X, y = self._toy()
        m = BinaryLR(epochs=10).fit(X, y)
        self.assertGreater(m.prob({1: 1.0}), 0.9)
        self.assertLess(m.prob({2: 1.0}), 0.1)

    def test_deterministic_under_seed(self):
        X, y = self._toy()
        a = BinaryLR(seed=3).fit(X, y)
        b = BinaryLR(seed=3).fit(X, y)
        self.assertEqual(a.w, b.w)
        self.assertAlmostEqual(BinaryLR.from_json(a.to_json()).prob({1: 1.0}), a.prob({1: 1.0}), places=4)

    def test_softmax_three_classes(self):
        X = [{0: 1.0}, {1: 1.0}, {2: 1.0}] * 40
        y = [0, 1, 2] * 40
        m = SoftmaxLR(3, epochs=10).fit(X, y)
        for c in range(3):
            p = m.probs({c: 1.0})
            self.assertEqual(max(range(3), key=p.__getitem__), c)
            self.assertAlmostEqual(sum(p), 1.0)


class Ranking(unittest.TestCase):
    def test_bm25_ranks_matching_sentence_first(self):
        sents = ["The term of this agreement is two years.",
                 "Recipient shall not reverse engineer any prototype.",
                 "Notices shall be in writing."]
        b = BM25().fit_idf(sents)
        s = b.scores("shall not reverse engineer", sents)
        self.assertEqual(max(range(3), key=s.__getitem__), 1)

    def test_average_precision(self):
        self.assertAlmostEqual(average_precision([3, 1, 2], {3}), 1.0)
        self.assertAlmostEqual(average_precision([1, 3, 2, 4], {3, 4}), (1 / 2 + 2 / 4) / 2)
        self.assertEqual(precision_recall_at_k([1, 3, 2], {3, 9}, 2), (0.5, 0.5))

    def test_wilson_known_value(self):
        lo, hi = wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)


class Check(unittest.TestCase):
    def _fit(self):
        reqs = [Requirement("r", "t", "text")]
        docs, scores = [], []
        for i in range(40):
            lab = "noncompliance" if i % 2 else "gap"
            docs.append(Document(f"d{i}", "f", "x", [(0, 1)], {"r": lab}, {"r": []}))
            scores.append({"r": [0.8 + i / 1000] if lab == "noncompliance" else [0.1 + i / 1000]})
        return EvidenceCheck.fit(docs, scores, reqs), reqs

    def test_noncompliance_needs_a_supporting_sentence(self):
        chk, _ = self._fit()
        self.assertTrue(chk.passes("noncompliance", "r", [0.05, 0.9]))
        self.assertFalse(chk.passes("noncompliance", "r", [0.05, 0.2]))

    def test_gap_fails_when_document_addresses_requirement(self):
        chk, _ = self._fit()
        self.assertTrue(chk.passes("gap", "r", [0.05]))
        self.assertFalse(chk.passes("gap", "r", [0.9]))


class Findings(unittest.TestCase):
    def test_summary_counts_false_flags_by_type(self):
        c = lambda t, g, a=True: Candidate("d", "r", t, 0.9, True, 0.9, a, g)
        test = [c("gap", "gap"), c("gap", "complies"), c("noncompliance", "noncompliance"), c("gap", "gap", False)]
        s = summarise(test, baseline(test, "argmax"))
        self.assertEqual(s["all"]["shown"], 3)
        self.assertEqual(s["all"]["false"], 1)
        self.assertEqual(s["gap"]["fdp"], 0.5)
        self.assertEqual(s["all"]["issues"], 3)


class Selection(unittest.TestCase):
    def test_layer_never_adds_a_finding(self):
        import random
        rng = random.Random(0)

        def make(n):
            out = []
            for _ in range(n):
                gold = rng.choice(["gap", "gap", "complies", "noncompliance"])
                conf = rng.random()
                flagged = rng.random() < 0.6
                out.append(Candidate("d", "r", "gap", conf, True, conf, flagged, gold))
            return out

        cal, test = make(400), make(400)
        for a in (0.05, 0.2, 0.5, 0.9):
            for m in ("bh", "bh_per_type", "by"):
                sel, p, _ = select(cal, test, a, method=m)
                self.assertTrue(all(test[i].argmax_flag for i in sel))
                self.assertTrue(all(p[i] == 1.0 for i, c in enumerate(test) if not c.argmax_flag))


@unittest.skipUnless(HAVE_DATA, "ContractNLI not downloaded")
class Data(unittest.TestCase):
    def test_span_offsets_round_trip(self):
        docs, reqs = load("dev")
        self.assertEqual(len(reqs), 17)
        for d in docs:
            for (a, b), s in zip(d.spans, d.sentences):
                self.assertEqual(d.text[a:b], s)
                self.assertTrue(0 <= a < b <= len(d.text))
            for rid, idx in d.evidence.items():
                self.assertTrue(all(0 <= i < len(d.spans) for i in idx))
                if d.labels[rid] == "gap":
                    self.assertEqual(idx, [])


if __name__ == "__main__":
    unittest.main()
