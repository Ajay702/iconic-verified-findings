// Benjamini-Hochberg, run in the browser on the conformal p-values exported by the engine.
// Mirrors flagcap.conformal.benjamini_hochberg and the per-type selection in flagcap.findings.

export type IssueType = "noncompliance" | "gap";

export function benjaminiHochberg(p: number[], alpha: number): Set<number> {
  const m = p.length;
  const order = p.map((_, i) => i).sort((a, b) => p[a] - p[b] || a - b);
  let k = 0;
  order.forEach((i, r) => {
    if (p[i] <= ((r + 1) * alpha) / m) k = r + 1;
  });
  return new Set(order.slice(0, k));
}

/** A separate BH pass per issue type, so each type's false-flag rate is capped on its own. */
export function selectPerType<T extends { type: IssueType; p: number }>(items: T[], alpha: number): Set<number> {
  const out = new Set<number>();
  for (const t of ["noncompliance", "gap"] as const) {
    const idx = items.flatMap((f, i) => (f.type === t ? [i] : []));
    const sel = benjaminiHochberg(
      idx.map((i) => items[i].p),
      alpha,
    );
    sel.forEach((j) => out.add(idx[j]));
  }
  return out;
}
