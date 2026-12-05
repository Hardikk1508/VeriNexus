"""Central configuration for VeriNexus.

All tunable constants live here so the algorithm has exactly one source of truth.
The CEVS weights and thresholds mirror docs/ALGORITHM.md sections 4-6; changing a
value here changes the documented behaviour, so update the doc alongside it.
"""
import os
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    # ---------------------------------------------------------------- LLM
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    # Used on the final retry when the primary model is rate-limited or erroring.
    GROQ_FAST_MODEL: str = "openai/gpt-oss-120b"
    # Tried in order when the models above are rate-limited. Each Groq model has
    # its own daily token budget (gpt-oss-20b: 200k/day, ~5 full runs).
    GROQ_FALLBACK_MODELS: List[str] = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

    # ---------------------------------------------------------------- web evidence
    TAVILY_API_KEY: str = ""
    RESULTS_PER_QUERY: int = 5
    # Min cosine between the user's question and a result's title + snippet.
    # Measured: on-topic results 0.48-0.66, off-topic ("is it good" -> Spotify,
    # Quora, Reddit) -0.07-0.13. Tavily's own score could not separate them:
    # junk scored 0.66, a relevant ScienceDirect paper 0.46.
    WEB_RELEVANCE_MIN: float = 0.30
    # Chunks kept per web page (best keyword match to the question). Whole pages
    # gave ~260 chunks per question and ~30 s of embedding on CPU.
    WEB_CHUNKS_PER_PAGE: int = 6
    # Claims verified concurrently (each is one Groq call for the LLM judge).
    VERIFY_WORKERS: int = 4
    # Each claim costs one ~1.5k-token judge call; Groq allows 8k tokens/min per model.
    MAX_CLAIMS: int = 8
    # Identical question + identical attachments -> stored result, no LLM calls.
    RESULT_CACHE: bool = True
    # Never searched. Note this also hides Stack Overflow answers for programming
    # questions; trim the list if VeriNexus is used for those.
    WEB_EXCLUDE_DOMAINS: List[str] = [
        "reddit.com", "stackoverflow.com", "quora.com", "pinterest.com",
    ]

    # ---------------------------------------------------------------- storage
    MONGODB_URI: str = ""
    MONGODB_DB: str = "verinexus"

    # ---------------------------------------------------------------- auth
    # Firebase project whose sign-in tokens are accepted (public, no secret: see
    # core/auth.py). Leave blank to disable auth entirely (every request is
    # treated as anonymous) — this keeps local dev working without Firebase.
    FIREBASE_PROJECT_ID: str = ""
    # On a public deploy: refuse requests (503) rather than run without auth
    # when FIREBASE_PROJECT_ID is missing.
    AUTH_REQUIRED: bool = False
    CHROMA_DIR: str = "./data/chroma"
    UPLOAD_DIR: str = "./data/uploads"

    # ---------------------------------------------------------------- models
    EMBED_MODEL: str = "all-MiniLM-L6-v2"
    # 8-bit weights: a third of the memory and 2.5x faster on CPU, vectors within
    # ~1% of full precision. false = full precision (more memory, slower).
    EMBED_QUANTIZED: bool = True
    # "local" runs a DeBERTa NLI head in-process; "llm" asks Groq to judge instead.
    NLI_BACKEND: str = "llm"
    LOCAL_NLI_MODEL: str = "MoritzLaurer/DeBERTa-v3-base-mnli"

    # ---------------------------------------------------------------- ingestion
    # Chunks pack whole sentences up to CHUNK_CHARS; consecutive chunks share
    # ~CHUNK_OVERLAP_CHARS of trailing sentences, so no sentence is cut in two.
    CHUNK_CHARS: int = 1000
    CHUNK_OVERLAP_CHARS: int = 200

    # ---------------------------------------------------------------- retrieval
    RRF_K: int = 60                    # ALGORITHM.md section 2
    EVIDENCE_PER_CLAIM: int = 5        # k in hybrid_retrieve(c_j, E, k=5)
    DRAFT_CONTEXT_CHUNKS: int = 12

    # ---------------------------------------------------------------- planning
    MAX_SUB_QUESTIONS: int = 5
    MAX_REPAIR_ROUNDS: int = 2         # loop bound R; worst case 3 draft passes

    # ---------------------------------------------------------------- CEVS weights
    # w_s + w_a + w_q = 0.85, deliberately not 1.0: one perfect uncorroborated
    # source must not reach certainty. w_x > w_a: a credible contradiction
    # outweighs a second agreeing source.
    W_SUPPORT: float = 0.45
    W_AGREEMENT: float = 0.25
    W_AUTHORITY: float = 0.15
    W_CONTRADICTION: float = 0.35

    # ---------------------------------------------------------------- thresholds
    ENTAIL_THRESHOLD: float = 0.60     # theta_e
    # NLI guards (verifier._guard). A passage can support a numeric claim only if
    # it contains at least one of the claim's numbers; it can contradict a claim
    # only if it is on the claim's topic. Measured claim/passage cosine: unrelated
    # 0.10, genuine contradictions 0.55-0.65.
    GUARD_MAX_ENTAIL_NO_NUMBER: float = 0.30
    GUARD_MIN_TOPIC_SIM: float = 0.40
    GUARD_MAX_CONTRA_OFF_TOPIC: float = 0.30
    REVIEW_THRESHOLD: float = 0.55     # tau_r, below this the run goes to a human

    BAND_VERIFIED: float = 0.75
    BAND_PARTIAL: float = 0.55
    BAND_WEAK: float = 0.30

    CONFLICT_CONTRA_MIN: float = 0.50
    CONFLICT_SUPPORT_MIN: float = 0.50

    PENALTY_CONFLICT: float = 0.15
    PENALTY_SINGLE_SOURCE: float = 0.20

    # ---------------------------------------------------------------- server
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]

    def validate(self) -> List[str]:
        """Return the names of config values needed for a full run but not set.

        Truthy result means the server is running degraded, not that it is broken:
        /api/health reports it and /api/research refuses only when GROQ_API_KEY
        is the missing piece.
        """
        missing: List[str] = []
        if not self.GROQ_API_KEY:
            missing.append("GROQ_API_KEY")
        if not self.TAVILY_API_KEY:
            missing.append("TAVILY_API_KEY")
        if not self.MONGODB_URI:
            missing.append("MONGODB_URI")
        return missing

    def ensure_dirs(self) -> None:
        for path in (self.CHROMA_DIR, self.UPLOAD_DIR):
            os.makedirs(path, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
