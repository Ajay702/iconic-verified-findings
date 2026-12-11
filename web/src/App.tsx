import { Card } from "@/components/ui/card";
import { FdrChart } from "@/sections/FdrChart";
import { LiveDemo } from "@/sections/LiveDemo";
import { curveAt, report, typeLabel } from "@/lib/report";
import { pct } from "@/lib/utils";

const fmt = (n: number) => Math.round(n).toLocaleString("en-US");

function Section({ id, title, lead, children }: { id: string; title: string; lead?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section id={id} className="mx-auto max-w-[1100px] border-t border-line px-6 py-16">
      <h2 className="text-xl font-semibold">{title}</h2>
      {lead && <p className="mt-2 max-w-[760px] text-muted">{lead}</p>}
      <div className="mt-8">{children}</div>
    </section>
  );
}

function Hero() {
  const raw = report.baselines.argmax.all;
  const at10 = curveAt(report.main, 0.1);
  const half = report.demo.n_test_docs;
  return (
    <section className="mx-auto max-w-[1100px] px-6 pb-16 pt-12">
      <p className="text-sm text-muted">Unofficial demo for Iconic · built from public data</p>
      <h1 className="mt-3 max-w-[860px] text-[32px] font-semibold leading-tight tracking-tight">
        Findings with a guaranteed false-flag rate
      </h1>
      <p className="mt-4 max-w-[760px] text-base leading-relaxed text-muted">
        Engineers stop trusting a review tool when too many of its flags are wrong. This verification layer sits between
        finding generation and the engineer. You set a risk budget α, and the findings shown come with a statistical
        guarantee: on average, at most α of them are false flags. Each one cites the sentences it rests on. The rest wait
        in a low-confidence tray.
      </p>

      <div className="mt-10 grid grid-cols-2 gap-6">
        <Card className="p-6">
          <p className="text-sm text-muted">Without the cap: a plain classifier's flags</p>
          <p className="mt-3 text-[32px] font-semibold tabular-nums">{pct(raw.fdp_mean)}</p>
          <p className="text-sm text-muted">of shown findings are false</p>
          <dl className="mt-5 space-y-1.5 text-sm">
            <div className="flex justify-between"><dt className="text-muted">Findings shown per {half} contracts</dt><dd className="tabular-nums">{fmt(raw.shown_mean)}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">False flags among them</dt><dd className="tabular-nums">{fmt(raw.false_mean)}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Promise you can make to an asset owner</dt><dd>None</dd></div>
          </dl>
        </Card>
        <Card className="border-accent/40 p-6">
          <p className="text-sm text-muted">With the cap at α = 0.10</p>
          <p className="mt-3 text-[32px] font-semibold tabular-nums text-accent">{pct(at10.all_fdp_mean)}</p>
          <p className="text-sm text-muted">of shown findings are false (promised: at most 10%)</p>
          <dl className="mt-5 space-y-1.5 text-sm">
            <div className="flex justify-between"><dt className="text-muted">Findings shown per {half} contracts</dt><dd className="tabular-nums">{fmt(at10.all_shown_mean)}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">False flags among them</dt><dd className="tabular-nums">{fmt(at10.all_shown_mean * at10.all_fdp_mean)}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Real issues kept</dt><dd className="tabular-nums">{fmt(at10.all_kept_mean)} of {fmt(at10.all_issues_mean)}</dd></div>
          </dl>
        </Card>
      </div>
      <p className="mt-4 text-sm text-muted">
        Measured on ContractNLI: {report.n_docs} held-out NDAs × 17 fixed requirements (standing in for an owner's checklist),
        averaged over {report.n_splits} random calibration/test splits.
      </p>
    </section>
  );
}

function Guarantee() {
  const raw = report.baselines.argmax.all;
  return (
    <Section
      id="result"
      title={`The cap holds: across ${report.n_splits} random splits, the real false-flag rate tracks α`}
      lead="Each split puts half the contracts in the calibration set and reviews the other half. The line is the mean real false-flag rate among shown findings; the band covers 90% of splits. The guarantee is about the average, so single splits scatter around α."
    >
      <div className="grid grid-cols-12 items-start gap-8">
        <div className="col-span-7">
          <FdrChart />
        </div>
        <div className="col-span-5">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-faint">
                <th className="py-2 font-medium normal-case">α</th>
                <th className="py-2 text-right font-medium">Real rate</th>
                <th className="py-2 text-right font-medium">90th pct</th>
                <th className="py-2 text-right font-medium">Issues kept</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {[0.05, 0.1, 0.2].map((a) => {
                const c = curveAt(report.main, a);
                return (
                  <tr key={a} className="border-b border-line">
                    <td className="py-2.5">{a.toFixed(2)}</td>
                    <td className="py-2.5 text-right">{pct(c.all_fdp_mean)}</td>
                    <td className="py-2.5 text-right text-muted">{pct(c.p90)}</td>
                    <td className="py-2.5 text-right">{fmt(c.all_kept_mean)} / {fmt(c.all_issues_mean)}</td>
                  </tr>
                );
              })}
              <tr>
                <td className="py-2.5 text-muted">No cap</td>
                <td className="py-2.5 text-right">{pct(raw.fdp_mean)}</td>
                <td className="py-2.5 text-right text-muted">n/a</td>
                <td className="py-2.5 text-right">{fmt(raw.kept_mean)} / {fmt(raw.issues_mean)}</td>
              </tr>
            </tbody>
          </table>
          <p className="mt-4 text-sm leading-relaxed text-muted">
            The price of the cap is recall: at α = 0.10 about half of the real issues are shown with the guarantee, and the
            rest sit in the tray for whoever wants to dig. Past α ≈ 0.15 the gap cap stops binding (every raw gap flag
            already fits), so the line bends below α. <span className="font-mono text-xs">make check</span> re-runs these{" "}
            {report.n_splits} splits and fails the build if the mean rate exceeds α by more than one point.
          </p>
        </div>
      </div>
    </Section>
  );
}

function ByType() {
  const raw = report.baselines.argmax;
  const types = ["gap", "noncompliance"] as const;
  return (
    <Section
      id="types"
      title="Each finding type gets its own cap, so a rare type cannot hide behind a common one"
      lead="Gaps (the requirement is not mentioned) are common and easy to confirm. Non-compliance is rare and harder: the classifier's non-compliance flags are wrong 40% of the time. With a separate cap per type, the layer shows few of them at tight α instead of passing on that error rate."
    >
      <div className="grid grid-cols-2 gap-6">
        {types.map((t) => (
          <Card key={t} className="p-5">
            <h3 className="font-medium">{typeLabel[t]} findings</h3>
            <table className="mt-3 w-full text-sm tabular-nums">
              <thead>
                <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-faint">
                  <th className="py-2 font-medium normal-case">α</th>
                  <th className="py-2 text-right font-medium">Shown</th>
                  <th className="py-2 text-right font-medium">Real rate</th>
                  <th className="py-2 text-right font-medium">Kept / real</th>
                </tr>
              </thead>
              <tbody>
                {[0.05, 0.1, 0.2].map((a) => {
                  const c = curveAt(report.main, a);
                  return (
                    <tr key={a} className="border-b border-line">
                      <td className="py-2">{a.toFixed(2)}</td>
                      <td className="py-2 text-right">{fmt(c[`${t}_shown_mean`])}</td>
                      <td className="py-2 text-right">{pct(c[`${t}_fdp_mean`])}</td>
                      <td className="py-2 text-right">{fmt(c[`${t}_kept_mean`])} / {fmt(c[`${t}_issues_mean`])}</td>
                    </tr>
                  );
                })}
                <tr>
                  <td className="py-2 text-muted">No cap</td>
                  <td className="py-2 text-right">{fmt(raw[t].shown_mean)}</td>
                  <td className="py-2 text-right">{pct(raw[t].fdp_mean)}</td>
                  <td className="py-2 text-right">{fmt(raw[t].kept_mean)} / {fmt(raw[t].issues_mean)}</td>
                </tr>
              </tbody>
            </table>
          </Card>
        ))}
      </div>
      <p className="mt-4 max-w-[760px] text-sm text-muted">
        Per-split figures, means over {report.n_splits} splits of {report.n_docs / 2} test contracts. Making the non-compliance
        column useful at α = 0.10 needs a stronger scorer (for example an LLM verifier behind the same interface), not a looser cap.
      </p>
    </Section>
  );
}

function EvidenceQuality() {
  const ev = report.evidence;
  const ck = report.check;
  const acc = report.accuracy;
  return (
    <Section
      id="evidence"
      title="Cited sentences are checked, not just attached"
      lead="A finding is only as useful as the passage it points to. The ranker picks the sentences, and a check sends a finding to the tray when its citations do not back it: a non-compliance with no sentence on the topic, or a gap where the contract does address the requirement."
    >
      <div className="grid grid-cols-3 gap-6">
        <Card className="p-5">
          <p className="text-sm text-muted">Evidence ranking, mean average precision</p>
          <p className="mt-2 text-[32px] font-semibold tabular-nums">{ev.learned.map.toFixed(3)}</p>
          <p className="mt-1 text-sm text-muted">
            BM25 on the requirement text: {ev.bm25.map.toFixed(3)}. Top sentence is a gold evidence sentence{" "}
            {pct(ev.learned["p@1"], 0)} of the time (BM25 {pct(ev.bm25["p@1"], 0)}); {ev.n_pairs.toLocaleString()} pairs.
          </p>
        </Card>
        <Card className="p-5">
          <p className="text-sm text-muted">Findings the evidence check sent to the tray</p>
          <p className="mt-2 text-[32px] font-semibold tabular-nums">{ck.failed_check}</p>
          <p className="mt-1 text-sm text-muted">
            of {fmt(ck.argmax_findings)} raw flags. {pct(ck.false_rate_failed, 0)} of them were false (95% CI{" "}
            {pct(ck.false_rate_failed_ci[0], 0)}–{pct(ck.false_rate_failed_ci[1], 0)}), against{" "}
            {pct(ck.false_rate_passed, 0)} of flags that passed.
          </p>
        </Card>
        <Card className="p-5">
          <p className="text-sm text-muted">Three-way verdict accuracy</p>
          <p className="mt-2 text-[32px] font-semibold tabular-nums">{pct(acc.accuracy)}</p>
          <p className="mt-1 text-sm text-muted">
            95% CI {pct(acc.doc_bootstrap95[0])}–{pct(acc.doc_bootstrap95[1])} (document bootstrap). For context, published
            zero-shot LLM results on ContractNLI are 70.5–72.9%.
          </p>
        </Card>
      </div>
    </Section>
  );
}

function Misses() {
  const misses = report.demo.misses.slice(0, 7);
  return (
    <Section
      id="limits"
      title="What still gets through, and the limits"
      lead={`On the demo split at α = 0.10, ${report.demo.misses.length} shown findings were false. A sample:`}
    >
      <div className="grid grid-cols-12 gap-8">
        <div className="col-span-7">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-faint">
                <th className="py-2 font-medium">Requirement</th>
                <th className="py-2 font-medium">Claimed</th>
                <th className="py-2 font-medium">Actually</th>
              </tr>
            </thead>
            <tbody>
              {misses.map((m) => (
                <tr key={m.doc + m.rid} className="border-b border-line">
                  <td className="py-2 pr-3">{m.title}</td>
                  <td className="py-2 pr-3 text-muted">{typeLabel[m.type]}</td>
                  <td className="py-2 text-muted">{typeLabel[m.gold]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <ul className="col-span-5 list-disc space-y-2 pl-5 text-sm leading-relaxed text-muted">
          <li>The guarantee bounds the average false-flag rate. It assumes new documents look like the calibration set; a new project type needs its own labelled calibration set.</li>
          <li>Pairs from one contract are correlated. Calibration and review are split by contract, and the repeated splits show the cap holds; Benjamini-Yekutieli is included for a dependence-free bound, at a large cost in recall.</li>
          <li>NDAs stand in for tenders and specifications. The engine is domain-agnostic; the models are not.</li>
          <li>The scorer is a small linear model trained in about two minutes, below fine-tuned transformers on this dataset.</li>
        </ul>
      </div>
    </Section>
  );
}

function PlugIn() {
  const steps = [
    {
      title: "After finding generation",
      body: "Input: a finding, its score and its cited passages, from whatever model produces them today. Output: shown or tray, a p-value, and the evidence check result.",
    },
    {
      title: "Calibrated per project type",
      body: "Engineers' accept and reject decisions on past reviews are the labels. Each blueprint gets its own calibration set, so every reviewed project tightens the next guarantee.",
    },
    {
      title: "Stated on every report",
      body: "The report states α, the expected number of false flags and the cited sentences. The same evaluation runs in CI and blocks a model change that breaks the promise.",
    },
  ];
  return (
    <Section id="plug" title="How it would fit into Iconic's reviews">
      <div className="grid grid-cols-3 gap-6">
        {steps.map((s, i) => (
          <Card key={s.title} className="p-5">
            <p className="font-mono text-xs text-faint">{i + 1}</p>
            <h3 className="mt-1 font-medium">{s.title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted">{s.body}</p>
          </Card>
        ))}
      </div>
    </Section>
  );
}

export default function App() {
  return (
    <main className="pb-16">
      <Hero />
      <div className="border-t border-line" />
      <LiveDemo />
      <Guarantee />
      <ByType />
      <EvidenceQuality />
      <Misses />
      <PlugIn />
      <footer className="mx-auto max-w-[1100px] border-t border-line px-6 pt-8 text-sm text-muted">
        Unofficial demo built from public information; not affiliated with Iconic. Data: ContractNLI by Yuta Koreeda and
        Christopher D. Manning (2021), CC BY 4.0, from{" "}
        <a className="text-accent underline-offset-2 hover:underline" href="https://stanfordnlp.github.io/contract-nli/">
          stanfordnlp.github.io/contract-nli
        </a>
        . Method: conformal selection (Jin and Candès, 2023) with Benjamini-Hochberg.
      </footer>
    </main>
  );
}
