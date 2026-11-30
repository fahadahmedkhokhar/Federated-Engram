"""Discover and stage the documented ADNI snapshot locally."""
import hashlib
import io
import json
import logging
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import rdata
from pypdf import PdfReader
from rdata.conversion import DEFAULT_CLASS_MAP

TABLES = (
    "DXSUM", "BLCHANGE", "PTDEMOG", "MMSE", "ADAS", "CDR", "MOCA", "FAQ",
    "NEUROBAT", "APOERES", "UCSFFSX7", "UPENNBIOMK_ROCHE_ELECSYS", "FOXLABBSI", "MEDHIST",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def discover(root: Path, out: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    files = [p for p in sorted(root.rglob("*")) if p.is_file()
             and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    candidates: dict[str, list[tuple[str, bytes]]] = {"DXSUM": [], "DATADIC": []}
    zip_inventory = {}
    for path in files:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                zip_inventory[str(path)] = archive.namelist()
                for name in archive.namelist():
                    for prefix in candidates:
                        if Path(name).name.upper().startswith(prefix + "_") and name.lower().endswith(".csv"):
                            candidates[prefix].append((f"{path}:{name}", archive.read(name)))
        for prefix in candidates:
            if path.name.upper().startswith(prefix + "_") and path.suffix.lower() == ".csv":
                candidates[prefix].append((str(path), path.read_bytes()))
    sources = {}
    for name, copies in candidates.items():
        if not copies or len({digest(data) for _, data in copies}) != 1:
            raise ValueError(f"Expected identical copies of one {name} snapshot")
        sources[name] = {"locations": [path for path, _ in copies], "sha256": digest(copies[0][1])}

    (package,) = [p for p in files if p.name.lower().startswith("adnimerge") and tarfile.is_tarfile(p)]
    (pdf,) = [p for p in files if p.suffix.lower() == ".pdf" and "methods" in p.name.lower()]
    methods = "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    required = ("no longer be provided", "COLPROT", "-4 or -1")
    if any(term not in methods for term in required):
        raise ValueError("Methods document differs from the reviewed ADNIMERGE2 release")
    dictionary = pd.read_csv(io.BytesIO(candidates["DATADIC"][0][1]), dtype=str).fillna("")
    definitions = dictionary[dictionary.TBLNAME.isin([*TABLES, "BLCHANGE"])]
    definitions.to_csv(out / "dictionary_extract.csv", index=False)
    for phase in ("ADNI3", "ADNI4"):
        codes = definitions.loc[(definitions.PHASE == phase) & (definitions.TBLNAME == "DXSUM")
                                & (definitions.FLDNAME == "DIAGNOSIS"), "CODE"]
        if not codes.str.replace(" ", "").str.contains("1=CN;2=MCI;3=Dementia", regex=False).any():
            raise ValueError(f"Unverified diagnosis definitions for {phase}")
    for phase in ("ADNIGO", "ADNI2", "ADNI3", "ADNI4"):
        codes = definitions.loc[(definitions.PHASE == phase) & (definitions.TBLNAME == "DXSUM")
                                & (definitions.FLDNAME == "DXDDUE"), "CODE"]
        if not codes.str.contains("1=Dementia due to Alzheimer", regex=False).any():
            raise ValueError(f"Unverified dementia etiology for {phase}")
    (out / "dictionary_inventory.csv").write_text(
        dictionary.groupby(["PHASE", "TBLNAME"]).size().rename("definitions").to_csv())
    (out / "methods.txt").write_text(methods)
    tables = {}
    constructors = dict(DEFAULT_CLASS_MAP)
    constructors.update({
        "Date": lambda value, attrs: pd.to_datetime(value, unit="D", origin="unix", errors="coerce"),
        "POSIXct": lambda value, attrs: pd.to_datetime(value, unit="s", utc=True, errors="coerce"),
    })
    with tarfile.open(package) as archive, tempfile.TemporaryDirectory() as staging:
        names = archive.getnames()
        (out / "archive_inventory.txt").write_text("\n".join(names) + "\n")
        for name in TABLES:
            (member,) = [n for n in names if n.endswith(f"/data/{name}.rda")]
            (doc,) = [n for n in names if n.endswith(f"/man/{name}.Rd")]
            documentation = archive.extractfile(doc).read()
            (out / f"{name}.Rd").write_bytes(documentation)
            if name == "DXSUM" and b"ADNI3, ADNI4, ADNI1, ADNI2, ADNIGO:} 1=CN ; 2=MCI ; 3=Dementia" not in documentation:
                raise ValueError("Package DXSUM does not document the reviewed phase mapping")
            staged = Path(staging) / f"{name}.rda"
            staged.write_bytes(archive.extractfile(member).read())
            logging.info("Converting %s", name)
            tables[name] = rdata.read_rda(staged, constructor_dict=constructors)[name]
            tables[name].to_parquet(out / f"{name}.parquet", index=False)
    sources.update({"package": {"path": str(package), "sha256": digest(package.read_bytes())},
                    "methods": {"path": str(pdf), "sha256": digest(pdf.read_bytes())},
                    "zip_inventory": zip_inventory, "baseline_changes": "ADNIMERGE2/data/BLCHANGE.rda"})
    (out / "provenance.json").write_text(json.dumps(sources, indent=2) + "\n")
    dx = pd.read_csv(io.BytesIO(candidates["DXSUM"][0][1]), dtype="string")
    dx.to_parquet(out / "DXSUM_download.parquet", index=False)
    return dx, tables
