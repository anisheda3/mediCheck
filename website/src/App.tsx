import { useEffect, useState } from "react";
import { Moon, PlugZap, Sun } from "lucide-react";
import { getApiBase, health, loadIndex, type Health } from "./lib/api";
import type { Settings, ShowcaseIndex } from "./lib/types";
import { CheckPage } from "./pages/CheckPage";
import { TwinsPage } from "./pages/TwinsPage";
import { ResultsPage } from "./pages/ResultsPage";
import { HowPage } from "./pages/HowPage";
import { ConnectDialog } from "./components/ConnectDialog";
import { REPO_URL, TEAM } from "./site";

const DEFAULTS: Settings = { retriever: "dense", k: 3, read: "full", rule: "learned", explain: true, abstain: true };
const NAV = [["#/", "Check", "Check"], ["#/twins", "Twin claims", "Twins"], ["#/results", "Results", "Results"], ["#/how", "How it works", "How"]] as const;

function useHash() {
  const [h, setH] = useState(window.location.hash || "#/");
  useEffect(() => { const f = () => { setH(window.location.hash || "#/"); window.scrollTo({ top: 0 }); }; addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  return h;
}

export default function App() {
  const hash = useHash();
  const [index, setIndex] = useState<ShowcaseIndex | null>(null);
  const [base, setBase] = useState(getApiBase());
  const [status, setStatus] = useState<Health | null>(null);
  const [connect, setConnect] = useState(false);
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [reportTo, setReportTo] = useState("editor@factcheck.example");
  const [dark, setDark] = useState(document.documentElement.classList.contains("dark"));

  useEffect(() => { loadIndex().then(setIndex); }, []);
  useEffect(() => { if (base) health(base, AbortSignal.timeout(10000)).then(setStatus).catch(() => setStatus(null)); }, [base]);
  useEffect(() => { document.documentElement.classList.toggle("dark", dark); try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch {} }, [dark]);

  const route = hash.split("?")[0];
  const claimId = route.startsWith("#/claim/") ? route.slice(8) : undefined;
  const live = !!(base && status);
  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-40 backdrop-blur-md border-b line" style={{ background: "color-mix(in oklab, var(--bg) 82%, transparent)" }}>
        <div className="mx-auto max-w-6xl px-4 h-16 flex items-center gap-4">
          <a href="#/" className="flex items-center gap-2 font-bold tracking-tight">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg text-white bg-[var(--color-accent)] text-sm">✓</span>
            <span className="hidden sm:inline">SciFact Claim Checker</span>
          </a>
          <nav className="flex items-center gap-1 text-sm overflow-x-auto">
            {NAV.map(([h, t, short]) => (
              <a key={h} href={h} className={`rounded-lg px-2.5 py-1.5 whitespace-nowrap transition ${(route === h || (h === "#/" && claimId)) ? "panel-2 font-semibold" : "ink-2 hover:text-[var(--ink)]"}`}><span className="hidden sm:inline">{t}</span><span className="sm:hidden">{short}</span></a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            <button onClick={() => setConnect(true)} className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm border ${live ? "" : "line ink-2"}`}
              style={live ? { borderColor: "var(--color-support)", color: "var(--color-support)" } : undefined} title="Connect the live Colab backend">
              <PlugZap size={15} /><span className="hidden md:inline">{live ? "Live" : "Showcase"}</span>
              <span className={`h-2 w-2 rounded-full ${live ? "bg-[var(--color-support)]" : "bg-[var(--ink-3)]"}`} />
            </button>
            <button onClick={() => setDark(!dark)} className="rounded-lg p-2 ink-2 hover:text-[var(--ink)]" aria-label="toggle theme">{dark ? <Sun size={17} /> : <Moon size={17} />}</button>
            {REPO_URL && <a href={REPO_URL} className="rounded-lg p-2 ink-2 hover:text-[var(--ink)]" aria-label="GitHub"><GithubMark /></a>}
          </div>
        </div>
      </header>

      <main className="flex-1">
        {route === "#/twins" ? <TwinsPage index={index} open={(id) => (window.location.hash = `#/claim/${id}`)} />
          : route === "#/results" ? <ResultsPage />
          : route === "#/how" ? <HowPage />
          : <CheckPage key={claimId ?? "home"} index={index} base={base} status={status} settings={settings} reportTo={reportTo}
              openConnect={() => setConnect(true)} initialId={claimId} />}
      </main>

      <footer className="border-t line">
        <div className="mx-auto max-w-6xl px-4 py-8 text-sm ink-3 flex flex-col sm:flex-row gap-3 sm:items-center">
          <p>P08 · Generative AI Systems · {TEAM.map((t) => t.name).join(" · ")}</p>
          <p className="sm:ml-auto">Data: SciFact (Wadden et al., 2020) · Models: Qwen3-4B-Instruct-2507, bge-small · Research demo, not medical advice</p>
        </div>
      </footer>

      <ConnectDialog open={connect} onClose={() => setConnect(false)} base={base} setBase={setBase} status={status} setStatus={setStatus}
        settings={settings} setSettings={setSettings} reportTo={reportTo} setReportTo={setReportTo} />
    </div>
  );
}

function GithubMark() {
  return (
    <svg viewBox="0 0 16 16" width="17" height="17" fill="currentColor" aria-hidden="true">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
    </svg>
  );
}
