"""Optional local download of the authors' benchmark inputs. No training or uploads."""
import argparse
import hashlib
from pathlib import Path
import ssl
import sys
import tempfile
from urllib.request import urlopen


REVISION = "d93bcb05ee2a9fc2c287e16e575e19a67a87c7d5"
SOURCE = f"https://raw.githubusercontent.com/DEEP-PolyU/KAEL_WSDM23/{REVISION}/"
FILES = {
    "UMLSdata/transe.txt": "43b339797602d2778840af0585cf12209a7fe405b157a339622aab93b6a269c2",
    "UMLSdata/complex.txt": "c5b10661c64173b730cad01140cb032490ad993f041697eae27b58dbf8279297",
    "UMLSdata/ckrl.txt": "ce3beee88901db82878baf2422027d9758bfebdecb8c9d4a728bd25ddec4385a",
    "UMLSdata/kgttm.txt": "673c9f5591705ef748eba9a503820b84bf463bb789a11ed87c043c45ec464384",
    "UMLSdata/dictionary.csv": "5d8333b2bed264f7e93ec56c018ffef46b0f421fded1db6315c1c4c28cae8391",
    "raw/UMLS-raw.txt": "a90055c0a19f1a5f189b2b9bab49c45e4c4d9bf07b34f66a78a2f9ec590c1212",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(directory, include_raw=False):
    context = ssl.create_default_context()
    # Python.org builds on macOS can have an empty default trust store.
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    for name, expected in FILES.items():
        if name.startswith("raw/") and not include_raw:
            continue
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if checksum(dest) != expected:
                raise ValueError(f"{dest} differs from upstream. Use a clean --directory.")
        else:
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                part = Path(temp) / "download"
                with urlopen(SOURCE + name, timeout=90, context=context) as stream, part.open("wb") as file:
                    while chunk := stream.read(1024 * 1024):
                        file.write(chunk)
                        if file.tell() > 25_000_000:
                            raise ValueError(f"unexpected file size for {dest}")
                if checksum(part) != expected:
                    raise ValueError(f"SHA-256 mismatch for {dest}")
                part.replace(dest)
        print(f"Verified {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--include-raw", action="store_true", help="also retrieve labeled triples")
    opts = parser.parse_args()
    try:
        fetch(opts.directory, opts.include_raw)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
