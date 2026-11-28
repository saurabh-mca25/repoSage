import os
import re
import json
import zipfile
import tempfile
import shutil
import requests
from pathlib import Path
from langchain_core.documents import Document


ALLOWED_EXTS = {
    # Python
    ".py", ".pyw",
    # C / C++
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh",
    # Other compiled / JVM
    ".java", ".kt", ".go", ".rs", ".cs", ".swift", ".scala",
    # Other interpreted
    ".js", ".jsx", ".ts", ".tsx", ".rb", ".php", ".sh",
    # Web / config / docs
    ".html", ".css", ".sql",
    ".md", ".mdx", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
}
# ipynb handled separately
ALLOW_IPYNB = True
# Env-overridable so eval/offline runs can raise the cap without touching the
# live app's default (kept conservative there to protect free-tier API quota).
MAX_FILES = int(os.environ.get("REPOSAGE_MAX_FILES", "8"))
MAX_FILE_SIZE = 500 * 1024  # 500KB
# Live default stays conservative for free-tier Gemini embedding quota.
# The eval passes 60_000 explicitly to expose truncation bugs; live can opt in
# with REPOSAGE_MAX_CHARS_PER_FILE=60000 at a higher quota cost.
MAX_CHARS_PER_FILE = int(os.environ.get("REPOSAGE_MAX_CHARS_PER_FILE", "10000"))
MAX_TOTAL_CHARS = int(os.environ.get("REPOSAGE_MAX_TOTAL_CHARS", "1500000"))
IGNORE_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules", ".mypy_cache", ".pytest_cache", "dist", "build", "chroma_db", ".github"}
IGNORE_FILES = {"package-lock.json", "yarn.lock", "poetry.lock"}

def parse_github_url(url: str):
    """Extract user/repo from github url. Returns (user, repo) or None"""
    url = url.strip().rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    # handle https://github.com/user/repo or github.com/user/repo or user/repo
    m = re.match(r"(?:https?://)?(?:www\.)?github\.com/([^/]+)/([^/]+)", url)
    if m:
        return m.group(1), m.group(2)
    # fallback user/repo
    if re.match(r"^[^/]+/[^/]+$", url):
        parts = url.split("/")
        return parts[0], parts[1]
    return None

def download_repo(url: str, dest_dir: str):
    """Download repo as zip. Tries main then master. Returns extracted root path."""
    parsed = parse_github_url(url)
    if not parsed:
        raise ValueError("Invalid GitHub URL. Use https://github.com/user/repo")
    user, repo = parsed
    # Try main then master
    for branch in ["main", "master"]:
        zip_url = f"https://github.com/{user}/{repo}/archive/{branch}.zip"
        try:
            resp = requests.get(zip_url, stream=True, timeout=30, allow_redirects=True)
            if resp.status_code == 200 and "zip" in resp.headers.get("Content-Type", "") or resp.status_code == 200 and len(resp.content) > 1000:
                # save to temp
                tmp_zip = os.path.join(tempfile.gettempdir(), f"{repo}_{branch}.zip")
                with open(tmp_zip, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                # extract
                extract_root = os.path.join(dest_dir, "repo")
                os.makedirs(dest_dir, exist_ok=True)
                with zipfile.ZipFile(tmp_zip, "r") as z:
                    z.extractall(dest_dir)
                # find extracted folder (repo-branch)
                extracted = [d for d in os.listdir(dest_dir) if os.path.isdir(os.path.join(dest_dir, d))]
                if not extracted:
                    raise ValueError("Failed to extract repo")
                # there should be one folder
                root = os.path.join(dest_dir, extracted[0])
                os.remove(tmp_zip)
                return root, f"{user}/{repo}"
            elif resp.status_code == 404:
                continue
            else:
                continue
        except Exception as e:
            if branch == "master":
                raise
            continue
    raise ValueError(f"Could not download repo {user}/{repo}. Check if repo is public and exists.")

def should_ignore(path: Path, root: Path):
    parts = path.relative_to(root).parts if path.is_relative_to(root) else path.parts
    for p in parts:
        if p in IGNORE_DIRS:
            return True
    if path.name in IGNORE_FILES:
        return True
    return False

CODE_EXTS = {
    ".py", ".pyw",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh",
    ".java", ".kt", ".go", ".rs", ".cs", ".swift", ".scala",
    ".js", ".jsx", ".ts", ".tsx", ".rb", ".php", ".sh",
    ".html", ".css", ".sql",
}


def _score_path(rel: str, ext: str) -> float:
    """Rank repository paths for the live app's small file cap.

    Code beats docs/config, ``src``/``lib`` beats other code, and tests/docs
    are demoted. The eval harness opts out of this ranking
    (``prioritize=False``) so its fixed walk-order corpus stays reproducible.
    """
    rel_low = rel.lower()
    score = 0.0
    if ext in CODE_EXTS:
        score += 10
        if "/src/" in rel_low or rel_low.startswith("src"):
            score += 5
        if "/lib/" in rel_low or rel_low.startswith("lib"):
            score += 3
        if "test" in rel_low or "spec" in rel_low or rel_low.startswith("test"):
            score -= 4
        if "/docs/" in rel_low or "/doc/" in rel_low:
            score -= 5
    elif ext == ".md":
        score += 2
        if rel_low == "readme.md" or rel_low.endswith("/readme.md"):
            score += 1
        if "changelog" in rel_low or "changes" in rel_low or "release" in rel_low:
            score -= 3
    elif ext == ".ipynb":
        score += 6
    elif ext in {".toml", ".yaml", ".yml", ".json", ".cfg", ".ini"}:
        score += 1
    score -= rel.count("/") * 0.5
    return score


def load_repo_documents(
    root: str,
    max_files: int = None,
    max_chars_per_file: int = None,
    max_total_chars: int = None,
    prioritize: bool = True,
):
    """Walk root and create a Document list with a ``source`` metadata field.

    ``prioritize=True`` (live app) ranks code ahead of docs/config so the
    small ``MAX_FILES`` cap does not fill up with README/config files.
    ``prioritize=False`` (eval harness) keeps plain ``os.walk`` order; the
    eval's 50-file corpus was measured that way and must stay reproducible.

    The caps override the module-level defaults (which themselves can be set
    via REPOSAGE_MAX_FILES / REPOSAGE_MAX_CHARS_PER_FILE /
    REPOSAGE_MAX_TOTAL_CHARS), so the eval can request a larger corpus
    without changing the live app's conservative defaults.
    """
    cap = max_files if max_files is not None else MAX_FILES
    per_file_cap = (
        max_chars_per_file if max_chars_per_file is not None else MAX_CHARS_PER_FILE
    )
    total_cap = max_total_chars if max_total_chars is not None else MAX_TOTAL_CHARS
    root_path = Path(root)
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if should_ignore(fpath, root_path):
                continue
            ext = fpath.suffix.lower()
            if ext == ".ipynb" and ALLOW_IPYNB:
                pass  # allow
            elif ext not in ALLOWED_EXTS:
                continue
            try:
                if fpath.stat().st_size > MAX_FILE_SIZE:
                    continue
            except OSError:
                continue
            rel = str(fpath.relative_to(root_path))
            candidates.append((fpath, rel, ext))

    if not candidates:
        raise ValueError("No readable files found in repo. Try another repo with .py/.md files.")

    if prioritize:
        # Equal scores are common (every src/requests/*.py ties). Break ties by
        # size first — larger core modules usually hold the main classes — then
        # by path, so selection is deterministic instead of following os.walk.
        def _priority_key(candidate):
            try:
                size = candidate[0].stat().st_size
            except OSError:
                size = 0
            return (-_score_path(candidate[1], candidate[2]), -size, candidate[1])

        candidates.sort(key=_priority_key)
        selected = candidates[:cap]
        # Keep one README for "what is this repo?" questions, but never let it
        # replace the only code file in a tiny cap.
        has_readme = any(
            rel.lower() == "readme.md" or rel.lower().endswith("/readme.md")
            for _, rel, _ in selected
        )
        if cap > 1 and not has_readme:
            readmes = [
                c for c in candidates
                if c[1].lower() == "readme.md" or c[1].lower().endswith("/readme.md")
            ]
            if readmes:
                selected[-1] = readmes[0]
        # Stable display order: code first, then path.
        selected.sort(key=lambda c: (0 if c[2] in CODE_EXTS else 1, c[1]))
        candidates = selected
    else:
        # Eval-only path: plain walk order, matching the locked corpus.
        candidates = candidates[:cap]

    docs = []
    total_chars = 0
    for fpath, rel, ext in candidates:
        try:
            if ext == ".ipynb":
                content = parse_ipynb(fpath)
            else:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            content = content.strip()
            if not content or len(content) < 20:
                continue
            if len(content) > per_file_cap:
                content = content[:per_file_cap] + "\n... [truncated]"
            remaining = total_cap - total_chars
            if remaining <= 200:
                break
            if len(content) > remaining:
                content = content[:remaining] + "\n... [truncated]"
            docs.append(Document(page_content=content, metadata={"source": rel, "ext": ext}))
            total_chars += len(content)
        except Exception:
            continue

    if not docs:
        raise ValueError("No readable files found in repo. Try another repo with .py/.md files.")
    return docs

def parse_ipynb(path: Path):
    """Extract markdown + code cells from ipynb."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        cells = data.get("cells", [])
        parts = []
        for cell in cells:
            ct = cell.get("cell_type", "")
            src = "".join(cell.get("source", []))
            if not src.strip():
                continue
            if ct == "markdown":
                parts.append(f"# Markdown Cell:\n{src}")
            elif ct == "code":
                parts.append(f"# Code Cell:\n{src}")
                outputs = cell.get("outputs", [])
                for out in outputs:
                    text = out.get("text") or out.get("data", {}).get("text/plain")
                    if text:
                        if isinstance(text, list):
                            text = "".join(text)
                        parts.append(f"# Output:\n{text[:1000]}")
        return "\n\n".join(parts)
    except Exception:
        return path.read_text(encoding="utf-8", errors="ignore")[:20000]
