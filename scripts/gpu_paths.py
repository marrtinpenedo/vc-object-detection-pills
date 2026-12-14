"""Resolve GPU work directories and interpreter paths without importing ML packages."""
import argparse
import os
from pathlib import Path


def work_root(explicit=None):
    value = explicit or os.getenv("PILLS_WORK") or os.getenv("PILLS_CAMPAIGN_WORK") or os.getenv("BASELINE_WORK")
    if value:
        return Path(value).resolve()
    store = os.getenv("STORE")
    if not store:
        raise ValueError("Define PILLS_WORK o STORE")
    return (Path(store) / "pills-baseline").resolve()


def backend_python(backend, work=None):
    override = os.getenv(f"PILLS_{backend.upper()}_PYTHON")
    envs = os.getenv("PILLS_ENVS")
    prefix = os.getenv(f"{backend.upper()}_ENV")
    if override:
        path = Path(override)
    elif envs:
        path = Path(envs) / backend / "bin/python"
    elif prefix:
        path = Path(prefix) / "bin/python"
    else:
        path = work_root(work) / "envs" / backend / "bin/python"
    # Keep a venv's bin/python symlink so Python locates its own environment.
    return path.absolute()


def executable(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"No hay intérprete ejecutable: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item", choices=("work", "driver", "cascade", "yolo"))
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    try:
        if args.item == "work":
            path = work_root(args.work)
        elif args.item == "driver":
            path = None
            for name in ("cascade", "yolo"):
                try:
                    path = executable(backend_python(name, args.work))
                except ValueError:
                    continue
                break
            if path is None:
                raise ValueError("No se encontró un intérprete ejecutable de Cascade o YOLO")
        else:
            path = executable(backend_python(args.item, args.work))
    except ValueError as error:
        parser.exit(1, f"Error: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
