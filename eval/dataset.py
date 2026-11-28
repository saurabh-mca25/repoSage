"""
Hand-written eval set for RepoSage's retrieval step, against psf/requests.

Each entry maps a natural-language question (the kind a real user would ask
RepoSage) to the source file(s) that should show up in the retrieved chunks
if retrieval is working, plus a symbol/string that should appear inside the
retrieved chunk. The source check measures file-level recall; the term check
catches "right file, wrong chunk" (e.g. the file was loaded but the relevant
class was truncated away).

Every `expected_sources` path below was confirmed to actually exist in this
loader's output for psf/requests (see run_eval.py's sanity check, which
re-verifies this at runtime so the set can't silently drift from the real
file list).

This measures retrieval only (recall@k / term_hit@k) — no LLM call, no cost,
fully deterministic given a fixed embedding model.
"""

EVAL_SET = [
    {
        "question": "How does requests handle HTTP Basic Authentication?",
        "expected_sources": ["src/requests/auth.py"],
        "expected_terms": ["HTTPBasicAuth"],
    },
    {
        "question": "Where is the Session class defined, and how does it persist cookies across requests?",
        "expected_sources": ["src/requests/sessions.py"],
        "expected_terms": ["class Session", "SessionRedirectMixin"],
    },
    {
        "question": "What exception is raised when a connection times out?",
        "expected_sources": ["src/requests/exceptions.py"],
        "expected_terms": ["ConnectionError", "ConnectTimeout"],
    },
    {
        "question": "How does requests wrap a raw urllib3 response into its own Response object?",
        "expected_sources": ["src/requests/models.py"],
        "expected_terms": ["class Response"],
    },
    {
        "question": "Where is HTTP connection pooling and retry logic implemented?",
        "expected_sources": ["src/requests/adapters.py"],
        "expected_terms": ["HTTPAdapter"],
    },
    {
        "question": "How does requests manage cookies and cookie jars?",
        "expected_sources": ["src/requests/cookies.py"],
        "expected_terms": ["RequestsCookieJar"],
    },
    {
        "question": "Where are the human-readable names for HTTP status codes like 404 defined?",
        "expected_sources": ["src/requests/status_codes.py"],
        "expected_terms": ["LookupDict", "codes:"],
    },
    {
        "question": "What module implements the pre-request and post-response hook system?",
        "expected_sources": ["src/requests/hooks.py"],
        "expected_terms": ["default_hooks"],
    },
    {
        "question": "Where is the case-insensitive dictionary used for HTTP headers implemented?",
        "expected_sources": ["src/requests/structures.py"],
        "expected_terms": ["CaseInsensitiveDict"],
    },
    {
        "question": "What do the top-level get(), post(), and put() convenience functions look like?",
        "expected_sources": ["src/requests/api.py"],
        "expected_terms": ["def get("],
    },
    {
        "question": "How does requests detect the installed root certificate bundle?",
        "expected_sources": ["src/requests/certs.py"],
        "expected_terms": ["from certifi import where"],
    },
    {
        "question": "Where is Python 2/3 compatibility handled in this codebase?",
        "expected_sources": ["src/requests/compat.py"],
        "expected_terms": ["basestring"],
    },
    {
        "question": "What utility functions does requests provide, like building default headers or parsing proxies?",
        "expected_sources": ["src/requests/utils.py"],
        "expected_terms": ["default_headers", "get_environ_proxies"],
    },
    {
        "question": "How can I get version and environment debug info for a bug report?",
        "expected_sources": ["src/requests/help.py"],
        "expected_terms": ["def info("],
    },
]
