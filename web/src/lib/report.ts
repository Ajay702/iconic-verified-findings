import raw from "@/data/report.json";
import type { IssueType } from "./bh";

export type Label = "complies" | "noncompliance" | "gap";

export interface CurvePoint {
  alpha: number;
  all_fdp_mean: number;
  all_fdp_p05: number;
  all_fdp_p95: number;
  all_kept_mean: number;
  all_shown_mean: number;
  all_issues_mean: number;
  noncompliance_fdp_mean: number;
  noncompliance_kept_mean: number;
  noncompliance_shown_mean: number;
  noncompliance_issues_mean: number;
  gap_fdp_mean: number;
  gap_kept_mean: number;
  gap_shown_mean: number;
  gap_issues_mean: number;
  share_within: number;
  share_within_2pt: number;
  p90: number;
}

export interface BaselineRow {
  fdp_mean: number;
  shown_mean: number;
  kept_mean: number;
  issues_mean: number;
  false_mean: number;
}

export interface FeaturedFinding {
  rid: string;
  type: IssueType;
  gold: Label;
  argmax: boolean;
  check: boolean;
  probs: Record<Label, number>;
  conf: number;
  p: number;
  cited: { i: number; score: number; text: string }[];
  gold_evidence: { i: number; text: string }[];
}

export interface Report {
  requirements: { rid: string; title: string; text: string }[];
  n_splits: number;
  n_docs: number;
  n_pairs: number;
  label_counts: Record<Label, number>;
  curves: Record<string, CurvePoint[]>;
  main: string;
  baselines: Record<"argmax" | "argmax+check" | "threshold", Record<"all" | IssueType, BaselineRow>>;
  accuracy: {
    accuracy: number;
    wilson95: [number, number];
    doc_bootstrap95: [number, number];
    macro_f1: number;
    per_class: Record<Label, { precision: number; recall: number; f1: number }>;
    n: number;
  };
  check: {
    argmax_findings: number;
    failed_check: number;
    false_rate_failed: number;
    false_rate_failed_ci: [number, number];
    false_rate_passed: number;
    true_findings_dropped: number;
  };
  check_thresholds: { tau_found: Record<string, number>; tau_silent: Record<string, number> };
  evidence: {
    n_pairs: number;
    learned: Record<string, number> & { map_ci: [number, number] };
    bm25: Record<string, number> & { map_ci: [number, number] };
  };
  demo: {
    n_cal_docs: number;
    n_test_docs: number;
    n_cal_findings: number;
    findings: { doc: string; rid: string; type: IssueType; gold: Label; check: boolean; p: number }[];
    n_issues: number;
    misses: { doc: string; rid: string; type: IssueType; gold: Label; q: number; title: string; file_name: string }[];
  };
  featured: { doc: string; file_name: string; n_sentences: number; findings: FeaturedFinding[] }[];
}

export const report = raw as unknown as Report;

export const reqTitle = (rid: string) => report.requirements.find((r) => r.rid === rid)?.title ?? rid;
export const reqText = (rid: string) => report.requirements.find((r) => r.rid === rid)?.text ?? "";

export const typeLabel: Record<Label, string> = {
  noncompliance: "Non-compliance",
  gap: "Gap",
  complies: "Complies",
};

export function curveAt(method: string, alpha: number): CurvePoint {
  const c = report.curves[method];
  return c.reduce((best, p) => (Math.abs(p.alpha - alpha) < Math.abs(best.alpha - alpha) ? p : best), c[0]);
}
