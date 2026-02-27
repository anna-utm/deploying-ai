"""
High-accuracy, keyless Wikipedia lookup for Nova

This module implements a robust, *non-agentic* Wikipedia search pipeline designed
for conversational use. It integrates:

    • Fast-path exact-title resolution (aliases, boilerplate stripping, canonical titles)
    • Multi-candidate Action API search with spell correction support
    • Ranking heuristics favoring:
          - title exactness
          - core token inclusion
          - snippet correlation
          - avoidance of disambiguation pages
    • REST summary endpoint for extract retrieval
    • Quoted-phrase retry for ambiguous multi-token queries
    • Session-scoped suggestion memory for conversational follow-ups (“Did you mean …?”)

Design goals:
    - High precision: prefer correct pages over broad matches.
    - No LLM or agentic planning — fully deterministic, API-driven.
    - Friendly error handling (429, 403, timeouts, disambiguation loops).
    - Strong Unicode normalization and token heuristics.
"""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import html
import re
import unicodedata
from urllib.parse import quote

# ---------------------------------------------------------------------------
# Wikimedia Endpoints
# ---------------------------------------------------------------------------

WIKI_SEARCH = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_TMPL = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
WIKI_PAGEPROPS = "https://en.wikipedia.org/w/api.php"

# ---------------------------------------------------------------------------
# Client Identity (required by Wikimedia UA policy)
# ---------------------------------------------------------------------------

# Well-formed UA helps upstream operators identify benign traffic patterns.
UA = (
    "NovaAssignmentChat/1.1 (+https://github.com/anna-utm/deploying-ai; "
    "contact: https://github.com/anna-utm/deploying-ai/issues) python-requests"
)
HEADERS = {
    "User-Agent": UA,
    "Api-User-Agent": UA,
}

# ---------------------------------------------------------------------------
# Requests session with retry/backoff logic
# ---------------------------------------------------------------------------

def _build_session() -> requests.Session:
    """
    Construct a resilient HTTP session with retry and exponential backoff.
    Helps avoid transient rate limits, network blips, or server hiccups.

    Returns:
        A configured requests.Session instance.
    """
    s = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,  # ~0.6s, 1.2s, 2.4s
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(HEADERS)
    return s

_SESSION = _build_session()
DEFAULT_TIMEOUT = 18  # corresponds to ~20s manual tests

# ---------------------------------------------------------------------------
# Algorithm tuning knobs
# ---------------------------------------------------------------------------

SEARCH_TOPK = 10         # number of search candidates fetched
DISAMBIG_PENALTY = 3     # penalty for disambiguation-leaning titles
SNIPPET_WEIGHT = 0.5     # contribution of snippet token overlap

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Basic HTML unescape + whitespace normalization."""
    text = html.unescape(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _norm(text: str) -> str:
    """
    Normalized form for search/ranking:
        - lowercase
        - accent stripping
        - collapse punctuation/underscores to spaces
    """
    t = (text or "").lower().strip()
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"[_\W]+", " ", t).strip()
    return t

def _tokenize(text: str) -> set:
    """Tokenize via normalized form."""
    return set(_norm(text).split())

def _looks_disambig_title(title: str) -> bool:
    """Simple heuristic: check if title string contains '(disambiguation)'."""
    return "(disambiguation)" in (title or "").lower()


# ---------------------------------------------------------------------------
# Fast-path exact-title helpers
# ---------------------------------------------------------------------------

_QUESTION_PREFIXES = [
    r"what\s+is\s+", r"what's\s+", r"define\s+", r"explain\s+",
    r"give\s+me\s+the\s+definition\s+of\s+", r"meaning\s+of\s+",
    r"tell\s+me\s+about\s+",
]

_STOPWORDS = {"what", "is", "the", "a", "an", "and", "or", "of", "in", "to", "for", "about"}

# Canonical alias table for frequent ML/DS topics
_ALIAS_TITLES = {
    frozenset({"cosine", "similarity"}): "Cosine similarity",
    frozenset({"tf", "idf"}): "Tf–idf",
    frozenset({"jaccard"}): "Jaccard index",
    frozenset({"edit", "distance"}): "Levenshtein distance",
    frozenset({"bayes", "theorem"}): "Bayes' theorem",
}
_ALIAS_TITLES.update({
    frozenset({"principal", "component", "analysis"}): "Principal component analysis",
    frozenset({"stochastic", "gradient", "descent"}): "Stochastic gradient descent",
    frozenset({"cross", "entropy"}): "Cross entropy",
})

def _strip_question_boilerplate(q: str) -> str:
    """
    Remove common natural-language prefixes to isolate the core subject.

    Example:
        "What is cosine similarity?" → "cosine similarity"
    """
    t = q.strip().lower()
    for pat in _QUESTION_PREFIXES:
        t = re.sub(rf"^{pat}", "", t, flags=re.IGNORECASE)
    return t.strip(" ?.!").strip()

def _fetch_summary(title: str):
    """
    Fetch page extract via the REST summary endpoint.

    Returns:
        dict with the decoded JSON body, or a lightweight error dict:
            {"error": "rate"} | {"error": "forbidden"} | {"error": "notfound"}
    """
    summary_url = WIKI_SUMMARY_TMPL.format(quote(title, safe=""))
    s = _SESSION.get(summary_url, timeout=DEFAULT_TIMEOUT, allow_redirects=True)

    if s.status_code == 429:
        return {"error": "rate"}
    if s.status_code == 403:
        return {"error": "forbidden"}
    if s.status_code == 404:
        return {"error": "notfound"}

    s.raise_for_status()
    return s.json()

def _summary_mentions_core_terms(summary: str, query: str) -> bool:
    """
    Guarantee that *all* core query tokens appear in the summary text.

    Protects against picking a loosely related concept whose snippet happened
    to match a token or two.
    """
    if not summary:
        return False

    def _dash_norm(x: str) -> str:
        """Treat en-dash/em-dash/hyphen variants uniformly."""
        return re.sub(r"[‐‑–—−]", "-", x)

    sset = _tokenize(_dash_norm(summary))
    qset = set(_tokenize(_dash_norm(query)))

    # Remove stopwords from the query
    stop = {"what", "is", "the", "a", "an", "and", "or", "of", "in"}
    qset = {t for t in qset if t not in stop}

    # If no meaningful tokens remain, everything trivially matches
    if not qset:
        return True

    return qset.issubset(sset)

def _try_exact_titles_first(query: str) -> str | None:
    """
    Deterministic pre-search resolution pathway:
        1) Strip "what is ..." boilerplate.
        2) Resolve aliases (e.g., "tf idf" → "Tf–idf").
        3) Attempt title-cased form (Cosine Similarity).
        4) Try "(statistics)" variant.

    If a valid page with a good summary is found, return formatted answer.
    """
    stripped = _strip_question_boilerplate(query)
    core_tokens = [t for t in _norm(stripped).split() if t and t not in _STOPWORDS]
    qset = set(core_tokens)

    # 1) Alias route
    for key, title in _ALIAS_TITLES.items():
        if key.issubset(qset):
            data = _fetch_summary(title)
            if isinstance(data, dict) and data.get("type") != "disambiguation" and not data.get("error"):
                extract = data.get("extract")
                if extract and _summary_mentions_core_terms(_clean(extract), " ".join(core_tokens)):
                    return (
                        f"**{title} — quick take:** {_clean(extract)}\n\n"
                        f"- Source: Wikipedia (summary endpoint)\n"
                        f"- Exact-title alias fast path."
                    )

    # 2–3) Title-cased candidate and "(statistics)" variation
    if core_tokens:
        candidate = " ".join(w.capitalize() for w in core_tokens)
        for title in (candidate, f"{candidate} (statistics)"):
            data = _fetch_summary(title)
            if isinstance(data, dict) and data.get("type") != "disambiguation" and not data.get("error"):
                extract = data.get("extract")
                if extract and _summary_mentions_core_terms(_clean(extract), " ".join(core_tokens)):
                    return (
                        f"**{title} — quick take:** {_clean(extract)}\n\n"
                        f"- Source: Wikipedia (summary endpoint)\n"
                        f"- Exact-title fast path."
                    )

    return None


# ---------------------------------------------------------------------------
# Action API Search
# ---------------------------------------------------------------------------

def _search_candidates(query: str, topk: int = SEARCH_TOPK):
    """
    Query Wikipedia's Action API to obtain search candidates.

    Returns:
        dict: {
            "results": [...],
            "suggestion": "...",
            "rewritten": "...",
        }
    or a dict containing {"error": "rate"}.
    """
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1,
        "srlimit": topk,
        "srinfo": "suggestion|rewrittenquery",
        "srenablerewrites": 1,
        "srprop": "snippet|titlesnippet",
    }
    r = _SESSION.get(WIKI_SEARCH, params=params, timeout=DEFAULT_TIMEOUT)

    if r.status_code == 429:
        return {"error": "rate"}

    r.raise_for_status()
    js = r.json()
    results = js.get("query", {}).get("search", []) or []

    data = [
        {"title": c.get("title", ""), "snippet": _clean(c.get("snippet", ""))}
        for c in results
    ]

    info = js.get("query", {}).get("searchinfo", {}) or {}
    suggestion = info.get("suggestion")
    rewritten = info.get("rewrittenquery")

    return {"results": data, "suggestion": suggestion, "rewritten": rewritten}


def _is_disambiguation(title: str) -> bool:
    """
    Check whether a title corresponds to a disambiguation page using the pageprops API.
    Falls back to heuristic detection if API lookup fails.
    """
    if not title:
        return False

    params = {
        "action": "query",
        "prop": "pageprops",
        "ppprop": "disambiguation",
        "titles": title,
        "format": "json",
        "utf8": 1,
        "redirects": 1,
    }
    r = _SESSION.get(WIKI_PAGEPROPS, params=params, timeout=DEFAULT_TIMEOUT)
    if not r.ok:
        return _looks_disambig_title(title)

    data = r.json().get("query", {}).get("pages", {})
    if not data:
        return _looks_disambig_title(title)

    page = next(iter(data.values()))
    pageprops = page.get("pageprops", {})
    return "disambiguation" in pageprops


# ---------------------------------------------------------------------------
# Candidate Ranking
# ---------------------------------------------------------------------------

def _rank_candidates(query: str, cands: list[dict]) -> list[dict]:
    """
    Rank raw Action API candidates by relevance.

    Scoring heuristics:
        + Exact normalized title match
        + All query tokens appear in title (high boost)
        + Startswith bonus (e.g., "cosine similarity (statistics)")
        + Title token overlap
        + Snippet token overlap
        - Penalty for missing query tokens
        - Penalty for disambiguation-leaning titles
    """
    qn = _norm(query)
    qtok = [t for t in qn.split() if t]
    qset = set(qtok)

    scored = []
    for c in cands:
        title = c["title"]
        tn = _norm(title)
        tset = set(tn.split())

        score = 0.0

        # 1) Exact match
        if tn == qn:
            score += 100

        # 2) All-core-token requirement (when >=2 tokens)
        if len(qset) >= 2:
            missing = qset - tset
            if not missing:
                score += 30
            else:
                score -= 25 * len(missing)
        else:
            # single-token queries: prefer basic token matches
            if qtok and qtok[0] in tset:
                score += 10

        # 3) Title startswith normalized query
        if tn.startswith(qn) and tn != qn:
            score += 8

        # 4) Title token overlap
        overlap_title = len(tset & qset)
        score += 5 * overlap_title

        # 5) Snippet overlap
        if c.get("snippet"):
            overlap_snip = len(_tokenize(c["snippet"]) & qset)
            score += 1.0 * overlap_snip

        # 6) Disambiguation penalty
        if _looks_disambig_title(title):
            score -= DISAMBIG_PENALTY

        scored.append({**c, "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


def _search_then_rank(query: str, topk: int) -> list[dict] | dict:
    """Helper that returns ranked search results (or propagates rate-limit dict)."""
    resp = _search_candidates(query, topk=topk)
    if isinstance(resp, dict) and resp.get("error") == "rate":
        return resp
    ranked = _rank_candidates(query, resp["results"] if isinstance(resp, dict) else (resp or []))
    if isinstance(resp, dict):
        ranked = {
            "ranked": ranked,
            "suggestion": resp.get("suggestion"),
            "rewritten": resp.get("rewritten"),
        }
    return ranked


# ---------------------------------------------------------------------------
# Public API — Stateless version
# ---------------------------------------------------------------------------

def wiki_search_summary(query: str) -> str:
    """
    Core, stateless Wikipedia lookup function (legacy path).

    Multi-stage flow:
      0. Try exact-title fast path (alias, stripped boilerplate).
      1. Fetch search candidates + possible spelling suggestions.
      2. If suggestion returned → surface “Did you mean <sug>?”
      3. Rank candidates; test each page for disambiguation & summary alignment.
      4. Quoted-phrase retry for multi-token queries.
      5. Otherwise return alternative title list.
    """
    # Allow user to directly paste a title to bypass search
    maybe_title = query.strip()
    if 3 <= len(maybe_title) <= 120 and " " in maybe_title:
        data = _fetch_summary(maybe_title)
        if isinstance(data, dict) and not data.get("error") and data.get("type") != "disambiguation":
            extract = data.get("extract")
            if extract and _summary_mentions_core_terms(_clean(extract), maybe_title):
                return (
                    f"**{data.get('title', maybe_title)} — quick take:** {_clean(extract)}\n\n"
                    f"- Source: Wikipedia (summary endpoint)\n"
                    f"- Direct title fetch."
                )

    try:
        # 0) Exact-title fast path
        exact = _try_exact_titles_first(query)
        if exact:
            return exact

        # 1) Basic search
        sr = _search_candidates(query, topk=SEARCH_TOPK)
        if isinstance(sr, dict) and sr.get("error") == "rate":
            return "Wikipedia is rate limiting right now—please try again in a few seconds."

        cands = sr["results"] if isinstance(sr, dict) else (sr or [])

        # 2) Spell correction / rewritten queries
        if isinstance(sr, dict):
            sug = sr.get("suggestion") or sr.get("rewritten")
            if sug and _norm(sug) != _norm(query):
                return f"Did you mean **{sug}**?"

        # 3) Evaluate ranked candidates
        ranked = _rank_candidates(query, cands)
        for c in ranked:
            title = c["title"]
            if _is_disambiguation(title):
                continue

            data = _fetch_summary(title)
            if isinstance(data, dict) and data.get("error"):
                err = data["error"]
                if err == "rate":
                    return "Wikipedia is rate limiting right now—please try again shortly."
                if err == "forbidden":
                    return (
                        "Wikipedia returned 403 (forbidden). "
                        "We are sending a compliant User‑Agent; this may be network filtering. "
                        "Retry or try another network."
                    )
                if err == "notfound":
                    continue

            if isinstance(data, dict) and data.get("type") == "disambiguation":
                continue

            extract = data.get("extract") if isinstance(data, dict) else None
            if not extract:
                continue

            extract = _clean(extract)
            if not _summary_mentions_core_terms(extract, query):
                continue

            return (
                f"**{title} — quick take:** {extract}\n\n"
                f"- Source: Wikipedia (summary endpoint)\n"
                f"- Non-agentic search with ranking."
            )

        # 4) Quoted-phrase retry
        q_tokens = _norm(query).split()
        if len(q_tokens) >= 2:
            quoted = f"\"{query}\""
            sr2 = _search_candidates(quoted, topk=SEARCH_TOPK)
            if isinstance(sr2, dict) and sr2.get("error") == "rate":
                return "Wikipedia is rate limiting right now—please try again in a few seconds."

            ranked2 = _rank_candidates(query, sr2["results"] if isinstance(sr2, dict) else (sr2 or []))
            for c in ranked2:
                title = c["title"]
                if _is_disambiguation(title):
                    continue
                data = _fetch_summary(title)
                if isinstance(data, dict) and data.get("type") == "disambiguation":
                    continue

                extract = data.get("extract") if isinstance(data, dict) else None
                if not extract:
                    continue

                extract = _clean(extract)
                if not _summary_mentions_core_terms(extract, query):
                    continue

                return (
                    f"**{title} — quick take:** {extract}\n\n"
                    f"- Source: Wikipedia (summary endpoint)\n"
                    f"- Quoted-phrase retry."
                )

        # 5) Final: alternatives list
        alts = [f"• {c['title']}" for c in ranked[:min(5, len(ranked))]] if ranked else []
        alt_block = "\n".join(alts) if alts else "• (no alternatives)"
        return (
            "The top results look ambiguous or lack a usable summary.\n\n"
            "Reply with the exact title you want (copy/paste one of these):\n"
            f"{alt_block}"
        )

    except requests.Timeout:
        return "The web search timed out. Please try again."
    except requests.RequestException as e:
        return f"Web search failed: {e.__class__.__name__}: {e}"


# ---------------------------------------------------------------------------
# State-aware version for Nova (preferred)
# ---------------------------------------------------------------------------

def _get_ws_state(state: dict | None) -> dict:
    """
    Ensure that the per-session web_search scratchpad exists.

    Used to store:
        state["web_search"]["last_suggestion"] = "<candidate>"
    """
    if state is None:
        return {}
    if "web_search" not in state:
        state["web_search"] = {}
    return state["web_search"]


def wiki_search_summary(query: str, state: dict | None = None) -> str:
    """
    State-aware Wikipedia lookup (Nova's main entry point).

    Enhances the core stateless version by remembering suggestions across turns:
      • If “Did you mean <X>?” is shown, store X in session.
      • If user replies “yes”, auto-fetch summary for X.
      • If user replies “no”, discard the stored suggestion.
      • Direct title queries still work (e.g., “cosine similarity (statistics)”).

    Steps (same as stateless version):
        0) exact-title fast path
        1) Action API search (candidates + spelling)
        2) suggestion prompt
        3) ranked main-pass evaluation
        4) quoted-phrase retry
        5) alternatives list
    """

    ws = _get_ws_state(state)

    # A. Direct-title fetch path
    maybe_title = query.strip()
    if 3 <= len(maybe_title) <= 120 and " " in maybe_title:
        data = _fetch_summary(maybe_title)
        if isinstance(data, dict) and not data.get("error") and data.get("type") != "disambiguation":
            extract = data.get("extract")
            if extract and _summary_mentions_core_terms(_clean(extract), maybe_title):
                ws.pop("last_suggestion", None)
                return (
                    f"**{data.get('title', maybe_title)} — quick take:** {_clean(extract)}\n\n"
                    f"- Source: Wikipedia (summary endpoint)\n"
                    f"- Direct title fetch."
                )

    # B. Accept “yes” confirmations to follow suggestion
    affirmative = {"yes", "y", "yeah", "yep", "ok", "sure"}
    if query.strip().lower() in affirmative:
        sug = ws.get("last_suggestion")
        if sug:
            data = _fetch_summary(sug)
            if isinstance(data, dict) and not data.get("error") and data.get("type") != "disambiguation":
                extract = data.get("extract")
                if extract and _summary_mentions_core_terms(_clean(extract), sug):
                    ws.pop("last_suggestion", None)
                    return (
                        f"**{data.get('title', sug)} — quick take:** {_clean(extract)}\n\n"
                        f"- Source: Wikipedia (summary endpoint)\n"
                        f"- Accepted suggested title."
                    )
            ws.pop("last_suggestion", None)

    # B2. Handle “no” rejections
    negative = {"no", "nope", "nah", "n"}
    if query.strip().lower() in negative:
        if "last_suggestion" in ws:
            ws.pop("last_suggestion", None)
        return (
            "Okay — not using the suggestion.\n"
            "Please paste the exact title you want, or ask a new question."
        )

    try:
        # 0) exact-title fast path
        exact = _try_exact_titles_first(query)
        if exact:
            ws.pop("last_suggestion", None)
            return exact

        # 1) primary search
        sr = _search_candidates(query, topk=SEARCH_TOPK)
        if isinstance(sr, dict) and sr.get("error") == "rate":
            return "Wikipedia is rate limiting right now—please try again in a few seconds."

        cands = sr["results"] if isinstance(sr, dict) else (sr or [])

        # 2) suggestion prompt
        if isinstance(sr, dict):
            sug = sr.get("suggestion") or sr.get("rewritten")
            if sug and _norm(sug) != _norm(query):
                ws["last_suggestion"] = sug
                return (
                    f"Did you mean **{sug}**?\n\n"
                    "Reply **yes** to use it, or paste the exact title you want."
                )

        # 3) ranked candidate path
        ranked = _rank_candidates(query, cands)
        for c in ranked:
            title = c["title"]
            if _is_disambiguation(title):
                continue
            data = _fetch_summary(title)

            if isinstance(data, dict) and "error" in data:
                err = data["error"]
                if err == "rate":
                    return "Wikipedia is rate limiting right now—please try again shortly."
                if err == "forbidden":
                    return (
                        "Wikipedia returned 403 (forbidden). "
                        "This could be network filtering; retry or switch networks."
                    )
                if err == "notfound":
                    continue

            if isinstance(data, dict) and data.get("type") == "disambiguation":
                continue

            extract = data.get("extract") if isinstance(data, dict) else None
            if not extract:
                continue

            extract = _clean(extract)
            if not _summary_mentions_core_terms(extract, query):
                continue

            ws.pop("last_suggestion", None)
            return (
                f"**{title} — quick take:** {extract}\n\n"
                f"- Source: Wikipedia (summary endpoint)\n"
                f"- Non‑agentic search with ranking."
            )

        # 4) quoted-phrase retry
        q_tokens = _norm(query).split()
        if len(q_tokens) >= 2:
            quoted = f"\"{query}\""
            sr2 = _search_candidates(quoted, topk=SEARCH_TOPK)
            if isinstance(sr2, dict) and sr2.get("error") == "rate":
                return "Wikipedia is rate limiting right now—please try again in a few seconds."

            ranked2 = _rank_candidates(query, sr2["results"] if isinstance(sr2, dict) else (sr2 or []))
            for c in ranked2:
                title = c["title"]
                if _is_disambiguation(title):
                    continue

                data = _fetch_summary(title)
                if isinstance(data, dict) and data.get("type") == "disambiguation":
                    continue

                extract = data.get("extract") if isinstance(data, dict) else None
                if not extract:
                    continue

                extract = _clean(extract)
                if not _summary_mentions_core_terms(extract, query):
                    continue

                ws.pop("last_suggestion", None)
                return (
                    f"**{title} — quick take:** {extract}\n\n"
                    f"- Source: Wikipedia (summary endpoint)\n"
                    f"- Quoted-phrase retry."
                )

        # 5) alternatives list
        alts = [f"• {c['title']}" for c in ranked[:min(5, len(ranked))]] if ranked else []
        alt_block = "\n".join(alts) if alts else "• (no alternatives)"
        return (
            "The top results look ambiguous (disambiguation pages) or lack a usable summary.\n\n"
            "Reply with the exact title you want (copy/paste one of these), and I’ll fetch it directly:\n"
            f"{alt_block}"
        )

    except requests.Timeout:
        return "The web search timed out. Please try again."
    except requests.RequestException as e:
        return f"Web search failed: {e.__class__.__name__}: {e}"
