#!/usr/bin/env python3
"""Fail closed on every reachable snapshot, including deleted historical files.
Local hooks prevent accidents; they are not a boundary against --no-verify,
modified hooks or an administrator. Install core.hooksPath in each clone.
"""
import os
from pathlib import PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile

FILES = {"README.md", "LICENSE.md", "CHANGELOG.md", ".gitignore", ".gitattributes",
         "Install aeAtmos (Mac).command", "Install aeAtmos (Windows).bat", "Install aeAtmos (Linux).sh"}
DIRECTORIES = {"Atmos", "installer", "docs", "examples", "hooks"}
PRIVATE = re.compile(r"(?im)(?:^|[\s{,])['\"]?access['\"]?\s*:\s*['\"]?private(?:['\"]|\s|[,}]|$)")
PERSONAL_PATH = re.compile(r"(?:/Users/|/home/)[A-Za-z0-9_.-]+/|[A-Z]:[\\/](?:Users|backup)[\\/]", re.I)

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)

def reject(reason):
    raise RuntimeError(reason)

def allowed(path):
    p = PurePosixPath(path)
    if any(x in {"..", ".env", "__pycache__", ".DS_Store"} or x.startswith(".env.") for x in p.parts):
        return False
    if p.suffix.lower() in {".pem", ".key", ".pyc", ".pyo"}:
        return False
    return path in FILES or (len(p.parts) > 1 and p.parts[0] in DIRECTORIES)

def main():
    tips = set()
    tag_messages = []
    for line in sys.stdin:
        fields = line.split()
        if len(fields) != 4:
            reject("malformed push input")
        oid = fields[1]
        if set(oid) == {"0"}:
            continue
        if not re.fullmatch(r"[a-f0-9]{40,64}", oid):
            reject("invalid object identifier")
        if git("cat-file", "-t", oid).strip() == b"tag":
            tag_messages.append(git("cat-file", "tag", oid))
        tips.add(git("rev-parse", oid + "^{commit}").decode().strip())
    if not tips:
        return
    blobs = set()
    messages = tag_messages
    commits = git("rev-list", *sorted(tips)).decode().splitlines()
    for commit in commits:
        messages.append(git("show", "-s", "--format=%B", commit))
        for entry in git("ls-tree", "-rz", commit).split(b"\0"):
            if not entry:
                continue
            meta, rawpath = entry.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            path = rawpath.decode("utf-8", errors="strict")
            if not allowed(path):
                reject("unapproved path in outgoing history (filename withheld)")
            if mode not in {"100644", "100755"} or kind != "blob":
                reject("symlink or submodule in outgoing history")
            blobs.add(oid)
    payloads = messages + [git("cat-file", "blob", oid) for oid in sorted(blobs)]
    for data in payloads:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            reject("unreviewable binary content")
        if "\0" in text:
            reject("binary content")
        frontmatter = re.match(r"\A---[ \t]*\r?\n(.*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|$)", text, re.S)
        if frontmatter and PRIVATE.search(frontmatter.group(1)):
            reject("access: private in outgoing history")
        if PERSONAL_PATH.search(text):
            reject("personal absolute path in outgoing history")
    scanner = shutil.which("gitleaks")
    if not scanner:
        reject("gitleaks missing; install with: brew install gitleaks")
    # Explicit built-in rules; no repository allowlists or environment overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")}
    with tempfile.TemporaryDirectory(prefix="hub-secret-check-") as tmp:
        config = os.path.join(tmp, "rules.toml")
        with open(config, "w") as f:
            f.write("[extend]\nuseDefault = true\n")
        for data in payloads:
            result = subprocess.run([scanner, "stdin", "--config", config,
                "--ignore-gitleaks-allow", "--redact=100", "--no-banner"],
                input=data, cwd=tmp, env=env, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            if result.returncode:
                reject("possible credentials or scanner failure; push blocked")
    print("Hub pre-push: approved paths, history and secret scan passed", file=sys.stderr)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Hub pre-push BLOCKED: " + (str(exc) if isinstance(exc, RuntimeError) else "validation failed"), file=sys.stderr)
        sys.exit(1)
