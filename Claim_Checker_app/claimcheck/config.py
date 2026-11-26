"""All settings in one place. Each path can be overridden with an environment variable."""
import json
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"                    # documents, claims, decision rule (exported from the final notebook)
CACHE_DIR = DATA_DIR / "cache"                 # new model calls made by the app are cached here
# The final notebook's artefacts folder (the Colab Drive folder): fine-tuned adapter, corpus embeddings, score caches.
ARTEFACTS_DIR = Path(os.getenv("CLAIM_ARTEFACTS", APP_DIR.parent / "P08_4B" / "artefacts"))

# --- models (the final system of P08_Colab_Qwen3_4B_v2.ipynb) ------------------------------------
LLM_NAME = os.getenv("CLAIM_LLM", "Qwen/Qwen3-4B-Instruct-2507")      # evidence agent, explainer, judge base
ADAPTER_DIR = ARTEFACTS_DIR / "lora_4b_full" / "all_cv"               # contrastive LoRA trained on all CV claims
ADAPTER_KEY = "lora4bfull"                                            # the notebook's cache-key prefix for this adapter
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GPU_MEMORY_GB = float(os.getenv("CLAIM_GPU_GB", "0"))   # 0 = automatic (whole model on the GPU if it fits, else offload)

# --- pipeline settings (chosen on CV in the notebook) ---------------------------------------------
_META = json.load(open(DATA_DIR / "pipeline_meta.json", encoding="utf-8")) if (DATA_DIR / "pipeline_meta.json").exists() else {}
TAU = _META.get("tau", 0.0008830457137489357)   # evidence threshold
K = _META.get("k", 3)                           # abstracts per claim
RETRIEVER = _META.get("retriever", "dense")
MAX_EVIDENCE_SENTS = 3
FIRST_STAGE_DEPTH, RRF_K, RERANK_DEPTH = 100, 60, 20
RETRIEVERS = ["dense", "dense+rr", "hybrid", "hybrid+rr", "bm25", "bm25+rr"]
LABELS = ["SUPPORT", "CONTRADICT", "NEI"]

# --- MCP server -------------------------------------------------------------------------------------
MCP_HOST = os.getenv("CLAIM_MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("CLAIM_MCP_PORT", "8766"))       # the course's Relay Ops app uses 8765
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"
MCP_SERVER_SCRIPT = APP_DIR / "mcp_server" / "scifact_server.py"

# --- harness ----------------------------------------------------------------------------------------
RECURSION_LIMIT = 25
RISKY_TOOLS = {"send_report"}          # the harness asks a human before running any of these
