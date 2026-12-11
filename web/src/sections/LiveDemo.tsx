import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, ChevronRight, X } from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { selectPerType } from "@/lib/bh";
import { report, reqText, reqTitle, typeLabel, type FeaturedFinding } from "@/lib/report";
import { cn, pct } from "@/lib/utils";

const key = (doc: string, rid: string) => `${doc}|${rid}`;

function Truth({ f, show }: { f: FeaturedFinding; show: boolean }) {
  if (!show) return null;
  const ok = f.gold === f.type;
  return (
    <span className={cn("inline-flex shrink-0 items-center gap-1 text-sm", ok ? "text-muted" : "text-bad")}>
      {ok ? <Check className="size-3.5" /> : <X className="size-3.5" />}
      {ok ? "Correct" : `False flag (${typeLabel[f.gold].toLowerCase()})`}
    </span>
  );
}

function closest(f: FeaturedFinding) {
  // For a gap, skip signature lines and headings: show the closest passage with real content.
  const readable = (t: string) => (t.match(/[A-Za-z]/g)?.length ?? 0) >= 30;
  return (f.type === "gap" && f.cited.find((c) => readable(c.text))) || f.cited[0];
}

function Evidence({ f, compact = false }: { f: FeaturedFinding; compact?: boolean }) {
  const top = closest(f);
  if (f.type === "gap" && compact) {
    return (
      <p className="mt-1.5 text-sm text-muted">
        Evidence check passed: no passage clears this requirement's relevance bar. Closest:{" "}
        <span className="font-mono text-xs">§{top.i}</span>, “{top.text.length > 70 ? top.text.slice(0, 68) + "…" : top.text}”
      </p>
    );
  }
  const isGap = f.type === "gap";
  return (
    <div className="mt-2 space-y-1">
      <p className="text-sm text-muted">{isGap ? "Closest passage (it does not address the requirement):" : "Cited sentence:"}</p>
      <blockquote
        className={cn(
          "line-clamp-2 rounded-md px-3 py-1.5 text-sm leading-relaxed",
          isGap ? "border border-dashed border-line text-muted" : "bg-mark text-ink",
        )}
      >
        <span className="mr-2 font-mono text-xs text-faint">§{top.i}</span>
        {top.text}
      </blockquote>
    </div>
  );
}

export function LiveDemo() {
  const [docId, setDocId] = useState(report.featured[0].doc);
  const [alpha, setAlpha] = useState(0.1);
  const [truth, setTruth] = useState(false);
  const [open, setOpen] = useState<string | null>(null);

  const selected = useMemo(() => {
    const sel = selectPerType(report.demo.findings, alpha);
    const keys = new Set<string>();
    sel.forEach((i) => keys.add(key(report.demo.findings[i].doc, report.demo.findings[i].rid)));
    const false_ = [...sel].filter((i) => report.demo.findings[i].gold !== report.demo.findings[i].type).length;
    return { keys, n: sel.size, false_ };
  }, [alpha]);

  const doc = report.featured.find((d) => d.doc === docId)!;
  const raw = doc.findings.filter((f) => f.argmax);
  const shown = doc.findings.filter((f) => selected.keys.has(key(doc.doc, f.rid)));
  const tray = raw.filter((f) => !selected.keys.has(key(doc.doc, f.rid)));
  const nTest = report.demo.n_test_docs;

  return (
    <section id="demo" className="mx-auto max-w-[1100px] px-6 py-16">
      <h2 className="text-xl font-semibold">The fix on one contract: each finding has to clear a bar set by α</h2>
      <p className="mt-2 max-w-[760px] text-muted">
        Every candidate finding gets a conformal p-value against {report.demo.n_cal_docs} labelled contracts. Benjamini-Hochberg
        then decides what is shown, across all {nTest} contracts under review at once. Drag α and findings move between the
        lists. This is the split with the median false-flag rate of the {report.n_splits}.
      </p>

      <div className="mt-6 flex flex-wrap items-center gap-x-8 gap-y-3 rounded-lg border border-line bg-white px-4 py-3">
        <label className="flex items-center gap-3 text-sm">
          <span className="text-muted">Contract</span>
          <Select value={docId} onValueChange={(v) => { setDocId(v); setOpen(null); }}>
            <SelectTrigger className="w-[300px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {report.featured.map((d) => (
                <SelectItem key={d.doc} value={d.doc}>
                  {d.file_name.length > 38 ? d.file_name.slice(0, 36) + "…" : d.file_name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </label>
        <div className="flex min-w-[300px] flex-1 items-center gap-3 text-sm">
          <span className="text-muted">Risk budget α</span>
          <Slider
            className="max-w-[220px]"
            min={0.01}
            max={0.3}
            step={0.01}
            value={[alpha]}
            onValueChange={([v]) => setAlpha(v)}
          />
          <span className="w-10 font-mono tabular-nums">{alpha.toFixed(2)}</span>
        </div>
        <label className="flex items-center gap-2 text-sm">
          <Switch checked={truth} onCheckedChange={setTruth} />
          <span className="text-muted">Show ground truth</span>
        </label>
      </div>

      <p className="mt-3 text-sm text-muted">
        Across the {nTest} contracts: <span className="text-ink">{selected.n} findings shown</span>, at most{" "}
        <span className="text-ink">{Math.round(alpha * selected.n)} expected to be false</span> (α × shown).
        {truth && (
          <>
            {" "}Actually false on this split: <span className="text-ink">{selected.false_}</span> (
            {pct(selected.n ? selected.false_ / selected.n : 0)}); the promise is an average over reviews.
          </>
        )}
      </p>

      <div className="mt-4 grid grid-cols-12 gap-6">
        <div className="col-span-4">
          <h3 className="text-sm font-medium">Before: every flag from the classifier ({raw.length})</h3>
          <ul className="mt-2 divide-y divide-line rounded-lg border border-line bg-white">
            {raw.map((f) => (
              <li key={f.rid} className="px-3 py-2 text-sm">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="truncate">{reqTitle(f.rid)}</span>
                  <span className="shrink-0 text-muted">{typeLabel[f.type]}</span>
                </div>
                <div className="h-5">
                  <Truth f={f} show={truth} />
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="col-span-8">
          <h3 className="text-sm font-medium">
            After: shown at α = {alpha.toFixed(2)} ({shown.length})
          </h3>
          <ul className="mt-2 space-y-2">
            <AnimatePresence initial={false}>
              {shown.length === 0 && (
                <li className="rounded-lg border border-dashed border-line px-4 py-3 text-sm text-muted">
                  Nothing on this contract clears the bar at this α. Raise α to see more, at a higher expected false-flag rate.
                </li>
              )}
              {shown.map((f) => (
                <motion.li
                  key={f.rid}
                  layout
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.18 }}
                  className="rounded-lg border border-line bg-white px-4 py-2.5"
                >
                  <div className="flex items-baseline justify-between gap-3">
                    <div className="text-sm">
                      <span className="font-medium">{typeLabel[f.type]}</span>
                      <span className="text-muted"> · {reqTitle(f.rid)}</span>
                    </div>
                    <div className="flex items-baseline gap-4">
                      <Truth f={f} show={truth} />
                      <span className="font-mono text-xs text-muted">p = {f.p.toFixed(4)}</span>
                    </div>
                  </div>
                  <p className="mt-0.5 text-sm text-muted">Requirement: {reqText(f.rid)}</p>
                  <Evidence f={f} compact />
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>

          <h3 className="mt-5 text-sm font-medium">Low-confidence tray ({tray.length})</h3>
          <ul className="mt-2 divide-y divide-line rounded-lg border border-line bg-wash/60">
            {tray.length === 0 && <li className="px-4 py-2.5 text-sm text-muted">Empty: every raw flag on this contract is shown.</li>}
            {tray.map((f) => {
              const isOpen = open === f.rid;
              return (
                <li key={f.rid} className="px-4 py-2.5 text-sm">
                  <button
                    className="flex w-full items-baseline justify-between gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
                    onClick={() => setOpen(isOpen ? null : f.rid)}
                  >
                    <span className="flex items-baseline gap-1.5">
                      <ChevronRight className={cn("size-3.5 self-center text-faint transition-transform", isOpen && "rotate-90")} />
                      <span>{typeLabel[f.type]}</span>
                      <span className="text-muted">· {reqTitle(f.rid)}</span>
                    </span>
                    <span className="flex items-baseline gap-4">
                      <Truth f={f} show={truth} />
                      <span className="text-muted">
                        {f.check ? <span className="font-mono text-xs">p = {f.p.toFixed(4)}</span> : "Failed evidence check"}
                      </span>
                    </span>
                  </button>
                  {isOpen && <Evidence f={f} />}
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </section>
  );
}
