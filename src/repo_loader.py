import os
import re
import json
import zipfile
import tempfile
import shutil
import requests
from pathlib import Path
from langchain_core.documents import Document


ALLOWED_EXTS = {".py", ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
# ipynb handled separately
ALLOW_IPYNB = True
MAX_FILES = 8
MAX_FILE_SIZE = 500 * 1024  # 500KB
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

def load_repo_documents(root: str):
    """Walk root and create Document list with metadata source."""
    root_path = Path(root)
    docs = []
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        # modify dirnames in-place to skip ignored
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fname in filenames:
            if file_count >= MAX_FILES:
                break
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
            except:
                continue

            rel = str(fpath.relative_to(root_path))
            try:
                if ext == ".ipynb":
                    content = parse_ipynb(fpath)
                else:
                    content = fpath.read_text(encoding="utf-8", errors="ignore")
                content = content.strip()
                if not content or len(content) < 20:
                    continue
                # truncate very long files to keep chunks under quota
                if len(content) > 10000:
                    content = content[:10000] + "\n... [truncated]"
                docs.append(Document(page_content=content, metadata={"source": rel, "ext": ext}))
                file_count += 1
            except Exception as e:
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
