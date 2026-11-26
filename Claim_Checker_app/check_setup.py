"""Check that everything the app needs is in place, and say how to fix anything that isn't.

    python check_setup.py           # quick checks, no language model needed (about 1 minute)
    python check_setup.py --full    # also loads the fine-tuned Qwen3-4B (downloads ~8 GB the first time) and checks a new claim
    python check_setup.py --warm    # --full, then pre-computes the explanations of the sidebar examples so the demo is instant
"""
import asyncio
import json
import sys
import time

OK, FAIL = "  [ OK ]", "  [FAIL]"
problems = []
sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Windows consoles default to a code page without → or ✓


def check(label, fn, fix):
    try:
        detail = fn()
        print(f"{OK} {label}" + (f" — {detail}" if detail else ""))
        return True
    except Exception as e:
        print(f"{FAIL} {label} — {type(e).__name__}: {e}\n         fix: {fix}")
        problems.append(label)
        return False


def python_version():
    assert sys.version_info >= (3, 10), f"found {sys.version.split()[0]}; the mcp package needs 3.10+"
    return sys.version.split()[0]


def packages():
    import importlib.util
    missing = [m for m in ("streamlit", "pandas", "langgraph", "langchain_core", "langchain_mcp_adapters", "mcp", "torch",
                           "transformers", "accelerate", "peft", "sentence_transformers", "rank_bm25")
               if importlib.util.find_spec(m) is None]
    assert not missing, f"missing: {', '.join(missing)}"


def data_files():
    from claimcheck import config, data, pipeline
    n_docs, n_claims = len(data.docs()), len(data.claims())
    assert n_docs == 5183 and len(data.test_ids()) == 300, (n_docs, len(data.test_ids()))
    r = pipeline.rule()
    return f"{n_docs} abstracts, {n_claims} claims, 300 test claims, decision rule (CV {r['cv_macro_f1']:.3f}), tau {config.TAU:.6f}"


def artefacts():
    from claimcheck import config, model
    need = [config.ADAPTER_DIR / "adapter_model.safetensors", config.ADAPTER_DIR / "adapter_config.json",
            config.ARTEFACTS_DIR / "bge_corpus.npy", config.ARTEFACTS_DIR / "cache_qwen3-4b.jsonl"]
    missing = [str(p) for p in need if not p.exists()]
    assert not missing, f"missing: {missing}"
    return (f"{config.ARTEFACTS_DIR} · adapter {model.adapter_hash()} · cached scores: {len(model.judge_scorer().cache):,} judge, "
            f"{len(model.evidence_scorer().cache):,} evidence")


def tokenizer():
    from claimcheck import model
    return f"{len(model.tokenizer())} tokens in the vocabulary"


def retrieval_matches():
    from claimcheck import config, data, retrieval
    log = config.ARTEFACTS_DIR / "v2" / "logs" / "final_system.jsonl"
    rows = [json.loads(l) for l in open(log, encoding="utf-8")][:25]
    same = sum([d for d, _ in retrieval.get_index().retrieve(data.claims()[r["claim_id"]]["claim"], "dense", 3)] == r["hits"] for r in rows)
    assert same == len(rows), f"{same}/{len(rows)} test claims retrieve the same abstracts as the Colab run"
    return f"{same}/{len(rows)} test claims retrieve exactly the Colab run's abstracts"


def cached_claim():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore
    from claimcheck.graph import build_system, new_turn

    async def run():
        g = await build_system("local", InMemorySaver(), InMemoryStore())
        return await g.ainvoke(new_turn("Dexamethasone decreases risk of postoperative bleeding."),
                               {"configurable": {"thread_id": "check", "user_id": "check", "explain": False}})
    t = time.time(); out = asyncio.run(run())
    assert out["verdict"] == "CONTRADICT" and out["decisive_doc"] == "23349986", (out["verdict"], out["decisive_doc"])
    return f"'Dexamethasone decreases risk of postoperative bleeding.' → CONTRADICT ({out['confidence']:.2f}) in {time.time() - t:.1f} s, from the cache"


def mcp_tools():
    from claimcheck.mcp_client import ensure_server, get_mcp_tools
    state = ensure_server()
    names = sorted(asyncio.run(get_mcp_tools()))
    assert "search_abstracts" in names, f"tools found: {names}"
    return f"server {state}; tools: {', '.join(names)}"


def live_claim():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore
    from claimcheck import model
    from claimcheck.graph import build_system, new_turn

    async def run():
        g = await build_system("local", InMemorySaver(), InMemoryStore())
        return await g.ainvoke(new_turn("Vitamin D supplementation reduces the risk of bone fractures in older adults."),
                               {"configurable": {"thread_id": "live", "user_id": "check"}})
    t = time.time(); model.load_model(); t_load = time.time() - t
    t = time.time(); out = asyncio.run(run())
    return (f"model on {model.status()} (loaded in {t_load:.0f} s); new claim → {out['verdict']} ({out['confidence']:.2f}) "
            f"with explanation in {time.time() - t:.0f} s")


def warm_examples():
    import app_examples
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore
    from claimcheck.graph import build_system, new_turn

    async def run():
        g = await build_system("local", InMemorySaver(), InMemoryStore()); done = 0
        for q in app_examples.CLAIMS:
            await g.ainvoke(new_turn(q), {"configurable": {"thread_id": f"warm-{done}", "user_id": "warm"}}); done += 1
        return done
    t = time.time(); n = asyncio.run(run())
    return f"{n} example claims checked with explanations in {time.time() - t:.0f} s; they are now instant in the app"


if __name__ == "__main__":
    print("SciFact Claim Checker — setup check\n")
    if not check("Python 3.10 or newer", python_version, "create the venv with a newer Python (see README, step 2)"):
        sys.exit(1)
    if not check("Python packages installed", packages, "pip install -r requirements.txt"):
        sys.exit(1)
    check("App data (documents, claims, decision rule)", data_files, "data/ comes with the app; re-copy the Claim_Checker_app folder")
    check("Notebook artefacts (adapter, corpus embeddings, score caches)", artefacts,
          "set CLAIM_ARTEFACTS to the P08_4B/artefacts folder (see README, step 1)")
    check("Qwen3-4B tokenizer (downloads a few MB the first time)", tokenizer, "check your internet connection for the first run")
    check("Retrieval reproduces the Colab run", retrieval_matches, "use the bge_corpus.npy of the final run (P08_4B/artefacts)")
    check("Agents answer a cached test claim (no model needed)", cached_claim, "see the error above")
    check("MCP server starts and lists its tools", mcp_tools, "see mcp_server.log in this folder")
    if ("--full" in sys.argv or "--warm" in sys.argv) and not problems:
        check("Fine-tuned Qwen3-4B loads and checks a new claim (downloads ~8 GB the first time)", live_claim,
              "free GPU/CPU memory (close other apps), or set CLAIM_GPU_GB=5")
    if "--warm" in sys.argv and not problems:
        check("Explanations of the sidebar examples pre-computed", warm_examples, "re-run; it continues where it stopped")
    print("\nAll good — start the app with:  streamlit run app.py" if not problems
          else f"\n{len(problems)} problem(s) to fix: {', '.join(problems)}")
    sys.exit(1 if problems else 0)
