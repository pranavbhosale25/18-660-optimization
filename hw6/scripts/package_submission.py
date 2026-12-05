"""Package the deliverables without environments, caches, or recursive ZIPs."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".venv", ".git", "__pycache__", ".pytest_cache", "tmp", ".agents", ".codex"}


def included(path):
    relative = path.relative_to(ROOT)
    return (path.is_file() and not any(p in EXCLUDED or p.endswith(".egg-info")
                                      for p in relative.parts)
            and path.suffix not in {".zip", ".pyc", ".aux", ".log", ".xdv", ".out"}
            and path.name != ".DS_Store")


if __name__ == "__main__":
    destination = ROOT / "Optimization_HW6_Submission.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if included(path):
                archive.write(path, Path("Homework_6") / path.relative_to(ROOT))
    print(f"Created {destination.name} ({destination.stat().st_size:,} bytes)")
