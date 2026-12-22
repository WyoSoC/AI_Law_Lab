"""Runtime configuration, loaded from environment / .env."""
from __future__ import annotations

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AILAWLAB_", extra="ignore")

    # --- inference tier -------------------------------------------------
    # Tailscale hostnames. The 10.99.252.x lab addresses are NOT routable from
    # the orchestrator, so they must never appear here.
    spark_hosts: list[str] = Field(default=["sqt-015", "sqt-016"])
    ollama_port: int = 11434

    chat_model: str = "gemma4:latest"
    embed_model: str = "nomic-embed-text:latest"
    # Installed models never offered to play a role: any whose name contains one of these
    # (case-insensitive). The Sparks carry uncensored variants for other work.
    hidden_models: list[str] = Field(default=["uncensored", "abliterated"])
    # Nor any larger than this: a Spark has 121 GB for a model and the context of every
    # request it serves at once, and one that ran out froze (2026-12-21).
    max_model_gb: float = 40.0

    # Measured 2026-07-23: aggregate throughput on a Spark plateaus at ~16 concurrent
    # requests (~160 tok/s). Beyond that, latency grows linearly while throughput stays
    # flat -- the extra requests simply queue inside Ollama. Admitting more than Ollama
    # runs at once buys nothing, commits a call to a Spark before one is free, and destroys
    # the latency signal in experiment results. Since 2026-12-22 the Sparks run 8
    # (OLLAMA_NUM_PARALLEL), so that qwen3.8 fits in memory; keep the two equal.
    slots_per_host: int = 8

    request_timeout_s: float = 300.0
    health_check_interval_s: float = 30.0

    # --- storage --------------------------------------------------------
    database_url: str = "postgresql://ailawlab:ailawlab@127.0.0.1:5433/ailawlab"

    # --- memory ---------------------------------------------------------
    short_term_token_budget: int = 6000
    compact_fraction: float = 0.5
    retrieval_top_k: int = 4
    retrieval_min_similarity: float = 0.55

    # --- rag ------------------------------------------------------------
    rag_top_k: int = 6
    rag_min_similarity: float = 0.35
    chunk_chars: int = 2400
    chunk_overlap: int = 300

    # --- online legal sources -------------------------------------------
    # Credentials are optional by design: two of the four providers need none, and the
    # other two degrade to a disabled panel rather than raising, so a fresh checkout
    # still gets a working Legal Sources page without anyone signing up for anything.
    courtlistener_token: str = ""   # free: courtlistener.com/profile/api. Without it
                                    # search works but full opinion text 401s, so hits
                                    # are ingested from their search snippet instead.
    govinfo_api_key: str = ""       # free: api.data.gov/signup
    # Open-web search for research agents (api.search.brave.com). Without a key the
    # "Search the open web" permission reports itself unavailable.
    brave_api_key: str = ""
    # SEC blocks generic user agents outright; their fair-access policy wants a real
    # contact address. Sending a fake one gets the whole institution rate-limited.
    sec_user_agent: str = "AI Law Lab (University of Wyoming) gojian@uwyo.edu"

    source_timeout_s: float = 45.0
    source_search_limit: int = 20
    # Each ingested document occupies embedding slots on the cluster for as long as it
    # takes to chunk and embed it, so a single click is capped rather than unbounded.
    source_max_ingest: int = 10

    # --- source material for AI-drafted casts ----------------------------
    # The whole source goes into one drafting prompt. ~12k words is ~17k tokens: a long news
    # feature or an opinion's syllabus and majority, with room left for gemma4 to write the
    # cast. A 40k-word Supreme Court PDF is cut to its first 12k words, with a visible note.
    source_max_words: int = 12_000
    source_max_bytes: int = 8_000_000

    # --- web links kept in a corpus ---------------------------------------
    # A corpus link is chunked, not put in one prompt, so it keeps far more than a drafting
    # source: 100k words covers a long opinion or a statute chapter page. How many links one
    # request adds is capped, because each one occupies embedding slots on the cluster.
    web_link_max_words: int = 100_000
    web_link_max_per_request: int = 20

    # --- keeping what research agents read online -------------------------
    # Agents may read any page whose site allows AI agents, but a full copy goes into a library
    # only when the rights check in keep_rules.py is positive. These US federal sites pass it
    # (with their subdomains); state and local sites are left off, since their works can be
    # copyrighted. A cited passage of a page that was not kept is stored with the citation, up
    # to this many characters.
    keep_sites: list[str] = Field(default=["supremecourt.gov", "uscourts.gov", "congress.gov",
                                           "govinfo.gov", "federalregister.gov", "ecfr.gov",
                                           "uscode.house.gov", "justice.gov"])
    unkept_excerpt_chars: int = 1500

    # --- crawling a page's links into a library ---------------------------
    # "Add everything linked from this page": the rules in crawler.py. Pages are fetched one
    # at a time at least crawl_delay_s apart (longer if robots.txt asks, up to
    # crawl_max_delay_s); one crawl takes at most crawl_max_pages.
    crawl_delay_s: float = 2.0
    crawl_max_delay_s: float = 30.0
    crawl_max_pages: int = 100
    crawl_user_agent: str = ("AILawLab-crawler/1.0 (+https://datahive.uwyo.edu/ai_law_lab/; "
                             "University of Wyoming legal research; gojian@uwyo.edu)")

    # --- agentic workflow (research agents) -------------------------------
    # The experiment's description is the research brief. A planner turns it into a plan the
    # researcher reviews; then one research agent per sub-question works in parallel and a
    # lead agent writes the answer. Agents decide for themselves when they have enough: the
    # step ceiling and the context share are safety nets, and the run's time limit
    # (adjustable per run) is the only budget. Its last step gets no tools, so it answers.
    agent_model: str = "gemma4:latest"    # planner, research agents and the write-up, unless
                                          # the experiment or the run chooses another
    agent_max_steps: int = 400            # per research agent
    agent_context_tokens: int = 65536
    agent_wrap_up_share: float = 0.85     # past this share of the context, the next step answers
    agent_keep_results: int = 3           # tool results kept whole in an agent's context; older
                                          # ones shrink to a line, its notes keep what mattered
    research_parallel: int = 4            # research agents working at once
    research_time_limit_min: int = 120    # default time limit for a run, in minutes
    research_time_limit_max: int = 24 * 60
    research_max_sub_questions: int = 8

    # --- outside sources for research agents ------------------------------
    # Two permissions: the legal databases (their own APIs) and the open web (Brave search
    # and any public page). Everything read is saved into a library and embedded first, so
    # a citation to it names a fixed copy.
    network_hits_per_source: int = 4
    web_hits: int = 8                   # results per open-web search
    # The name research agents read web pages under; robots.txt rules for it (and for the
    # well-known AI agents, site_rules.AI_AGENTS) are obeyed before a page is read.
    agent_user_agent: str = ("AILawLab-agent/1.0 (+https://datahive.uwyo.edu/ai_law_lab/; "
                             "University of Wyoming legal research; gojian@uwyo.edu)")

    # --- roleplay --------------------------------------------------------
    # A negotiation needs room to actually move: 12 turns is roughly three exchanges per
    # side, which tends to end with positions restated rather than shifted. The moderator
    # still ends a scene early on agreement or a clear impasse, so the default is a ceiling.
    default_max_turns: int = 100
    max_turns_limit: int = 100
    # Measured 2026-09-14 on a live run: a 1000-word turn (reply, private notes, moderator)
    # takes roughly 26-30 s, rising as prompts grow, so a full 100-turn scene takes about an
    # hour; at the default of 2000 words the pages estimate about 1 h 40 min.
    # graphs/roleplay_policy.ESTIMATE holds the figures the pages show.
    default_word_limit: int = 2000
    word_limit_max: int = 2000
    # A role played by a person: how long the run waits for their reply before the exchange
    # moves on without it (0 waits as long as it takes). Set per run at launch.
    reply_minutes_default: int = 30
    reply_minutes_max: int = 1440

    # --- web ------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8088

    # Mount point when served behind a reverse proxy at a subpath, e.g. "/ai_law_lab".
    # Empty means the app owns the root. Every link, form action, redirect and fetch()
    # in the UI is built from this, so it must match the proxy's ProxyPass path exactly.
    url_prefix: str = ""

    # --- accounts (see docs/keycloak.md) ---------------------------------
    # Sign-in is required everywhere but the About page and static files. Turning it off
    # is for local development only: every request then acts as a built-in admin.
    auth_required: bool = True
    # Where browsers reach the app, used to build the sign-in callback address.
    public_url: str = "https://datahive.uwyo.edu/ai_law_lab"
    # Keycloak's realm as browsers see it (it is also the tokens' issuer), and as this
    # server reaches it: datahive cannot reach its own public address, so token exchange
    # and key lookups go over loopback.
    oidc_issuer: str = "https://datahive.uwyo.edu/sso/realms/ailawlab"
    oidc_internal_url: str = "http://127.0.0.1:8180/sso/realms/ailawlab"
    oidc_client_id: str = "ai-law-lab"
    oidc_client_secret: str = ""
    # Signs the session cookie. Generated into .env; changing it signs everyone out.
    session_secret: str = ""
    session_hours: int = 12
    # Verified addresses made admins on sign-in (comma-separated), and domains whose
    # verified addresses are approved as researchers without waiting for an admin.
    admin_emails: str = ""
    auto_approve_domains: str = "uwyo.edu"
    # Outgoing mail for access-request notices: admins hear of new requests, people hear
    # when theirs is decided. The same server Keycloak uses (KC_SMTP_*), or AILAWLAB_SMTP_*.
    # With no host, nothing is sent and the Users page's badge is the only notice.
    smtp_host: str = Field(default="", validation_alias=AliasChoices("AILAWLAB_SMTP_HOST", "KC_SMTP_HOST"))
    smtp_port: int = Field(default=587, validation_alias=AliasChoices("AILAWLAB_SMTP_PORT", "KC_SMTP_PORT"))
    smtp_from: str = Field(default="", validation_alias=AliasChoices("AILAWLAB_SMTP_FROM", "KC_SMTP_FROM"))
    smtp_user: str = Field(default="", validation_alias=AliasChoices("AILAWLAB_SMTP_USER", "KC_SMTP_USER"))
    smtp_password: str = Field(default="", validation_alias=AliasChoices("AILAWLAB_SMTP_PASSWORD", "KC_SMTP_PASSWORD"))
    smtp_starttls: bool = Field(default=True, validation_alias=AliasChoices("AILAWLAB_SMTP_STARTTLS", "KC_SMTP_STARTTLS"))

    @field_validator("url_prefix")
    @classmethod
    def _normalise_prefix(cls, v: str) -> str:
        """Accept 'ai_law_lab', '/ai_law_lab' or '/ai_law_lab/' -- store '/ai_law_lab'.

        Concatenation sites all assume no trailing slash, so normalising here keeps a
        stray slash in .env from producing '//experiments' links.
        """
        v = v.strip().strip("/")
        return f"/{v}" if v else ""

    @property
    def embed_dim(self) -> int:
        return 768  # nomic-embed-text

    def base_urls(self) -> list[str]:
        return [f"http://{h}:{self.ollama_port}" for h in self.spark_hosts]


settings = Settings()
