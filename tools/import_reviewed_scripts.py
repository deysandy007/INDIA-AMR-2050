"""Import exact reviewed script bytes from the local reproducibility inventory.

Requires Git, GitHub CLI (authenticated), and Python 3. Run from a clean
clone of this repository after setting its visibility to private.
Does not execute any research scripts or upload numerical data.
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import shutil
import subprocess

REPO = "deysandy007/INDIA-AMR-2050"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(r"D:\India AMR\INDIA_AMR_FINAL_MANUSCRIPT\FINAL_REPRODUCIBILITY_CANDIDATES\scripts")
BRANCH = "reviewed-script-import"


def command(*args, capture=False):
    return subprocess.run(
        args, cwd=ROOT, check=True, text=True,
        capture_output=capture
    ).stdout if capture else subprocess.run(args, cwd=ROOT, check=True)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def visibility_check():
    meta = json.loads(command("gh", "repo", "view", REPO, "--json",
                              "nameWithOwner,visibility", capture=True))
    require(meta["nameWithOwner"].lower() == REPO.lower(), "Wrong repository.")
    require(meta["visibility"].upper() == "PRIVATE",
            "STOP: Change repository visibility to Private before importing unpublished scripts.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--push", action="store_true",
                        help="Commit and push the verified scripts to a review branch.")
    args = parser.parse_args()
    for program in ("git", "gh"):
        require(shutil.which(program), f"Install {program} first.")
    visibility_check()
    remote = command("git", "remote", "get-url", "origin", capture=True).strip()
    require(remote.rstrip("/").removesuffix(".git") in
            ("https://github.com/" + REPO, "git@github.com:" + REPO,
             "ssh://git@github.com/" + REPO), "Unexpected origin remote.")
    require(not command("git", "status", "--porcelain", capture=True).strip(),
            "Use a clean clone; existing local changes must be preserved.")
    require(command("git", "branch", "--show-current", capture=True).strip() == "main",
            "Start on the main branch.")
    require(args.source.is_dir(), f"Source folder not found: {args.source}")
    with (ROOT / "docs" / "script_import_manifest.tsv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f, delimiter="\t"))
    require(len(manifest) == 13, "Unexpected manifest length.")
    prepared = []
    for row in manifest:
        source = args.source / row["source_filename"]
        dest = ROOT / row["destination"]
        require(source.is_file(), f"Missing: {source}")
        require(dest.is_relative_to(ROOT / "scripts"), f"Invalid destination: {dest}")
        require(not dest.exists(), f"Refusing to overwrite {dest}")
        data = source.read_bytes()
        require(hashlib.sha256(data).hexdigest() == row["sha256"], f"Hash mismatch: {source}")
        ast.parse(data.decode("utf-8-sig"), filename=str(source))
        prepared.append((dest, data))
        print("VERIFIED", source.name, "->", dest.relative_to(ROOT))
    if not args.push:
        print("Dry run complete. Repeat with --push to import.")
        return
    visibility_check()
    command("git", "fetch", "origin", "main")
    require(command("git", "rev-parse", "HEAD", capture=True).strip() ==
            command("git", "rev-parse", "origin/main", capture=True).strip(),
            "Local main is not up to date. Clone again or fast-forward.")
    command("git", "switch", "-c", BRANCH)
    for dest, data in prepared:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        # Disable text line ending conversion for these exact archived bytes.
    attributes = ROOT / ".gitattributes"
    require(not attributes.exists(), "Existing .gitattributes requires review.")
    attributes.write_text("scripts/**/*.py -text\n", encoding="utf-8")
    command("git", "add", "--", ".gitattributes",
            *[str(d.relative_to(ROOT)) for d, _ in prepared])
    for dest, data in prepared:
        # Verify staged bytes rather than relying solely on working-tree hashes.
        staged = subprocess.check_output(
            ["git", "show", ":" + dest.relative_to(ROOT).as_posix()], cwd=ROOT)
        require(staged == data, f"Staged byte mismatch: {dest}")
    command("git", "commit", "-m", "Import 13 verified analysis script candidates")
    visibility_check()
    command("git", "push", "-u", "origin", BRANCH)
    print("Imported 13 scripts on review branch:", BRANCH)
    print("Review URL: https://github.com/" + REPO + "/tree/" + BRANCH)


if __name__ == "__main__":
    main()
