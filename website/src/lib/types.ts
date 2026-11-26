export type Verdict = "SUPPORT" | "CONTRADICT" | "NEI";

export interface Hit { doc_id: string; title: string; score: number; sentences: string[] }
export interface Evidence { selected: number[]; scores: number[] }
export interface Decision {
  verdict: Verdict; confidence: number; abstained: boolean; threshold: number;
  decisive_doc: string | null; quotes: string[]; quotes_verbatim: boolean;
}
export interface Gold {
  claim_id: string; label: Verdict | "MIXED"; split: string; evidence_docs: string[];
  sentences: Record<string, number[]>;
}
export interface Settings { retriever: string; k: number; read: "full" | "selected"; rule: "learned" | "v1"; explain: boolean; abstain: boolean }

/** One answer of the system: built from the live event stream, or loaded whole from the showcase files. */
export interface CheckResult {
  route: "check" | "search" | "email";
  claim: string;
  gold?: Gold | null;
  settings?: Settings;
  hits?: Hit[];
  evidence?: Record<string, Evidence>;
  judge?: Record<string, [number, number, number]>;
  decision?: Decision;
  explanation?: { text: string; verbatim: boolean };
  results?: { doc_id: string; title: string; score: number }[];
  source: "showcase" | "live";
  times?: Partial<Record<Stage, number>>;
}

export type Stage = "route" | "retrieval" | "evidence" | "judge" | "decision" | "explanation" | "final";

export interface IndexClaim { id: string; claim: string; gold: string; verdict: Verdict; confidence: number; abstained: boolean; correct: boolean; explained: boolean }
export interface ShowcaseIndex {
  claims: IndexClaim[]; featured: { id: string; why: string }[]; twins: [string, string][];
  external: string[]; threshold: number; frozen_test_sha1: string;
}

export interface Draft { tool: string; to: string; subject: string; body: string }
