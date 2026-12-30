"""Finalize the SBOM of a local unsigned Maturin wheel in its clean build checkout.

CycloneDX bom-ref is a document-local opaque identifier. Derive local component
identifiers from the verified Git tree and Cargo component, preserving every
edge and package field. Keep the raw Maturin artifact separately.
"""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def finalize(raw, folder):
    root = Path.cwd().resolve()
    require(not git("status", "--porcelain"), "dirty source checkout")
    tree = git("rev-parse", "HEAD^{tree}")
    with zipfile.ZipFile(raw) as archive:
        names = archive.namelist()
        require(len(set(names)) == len(names), "duplicate archive member")
        require(not any(n.endswith(("RECORD.jws", "RECORD.p7s")) for n in names), "signed wheel")
        record, = [n for n in names if n.endswith(".dist-info/RECORD")]
        sbom, = [n for n in names if ".dist-info/sboms/" in n and n.endswith(".cyclonedx.json")]
        data = {name: archive.read(name) for name in names}
        entries = archive.infolist()
    rows = list(csv.reader(io.StringIO(data[record].decode())))
    require(sorted(row[0] for row in rows) == sorted(names), "invalid inventory")
    for name, h, size in rows:
        if name != record:
            require(h == digest(data[name]) and size == str(len(data[name])), "invalid RECORD")
    doc = json.loads(data[sbom])
    component = doc["metadata"]["component"]
    old = component["bom-ref"]
    identity = component["name"] + "@" + component["version"]
    require(old == "path+" + root.as_uri() + "#" + identity, "unexpected Cargo root")
    local = [component, *component.get("components", [])]
    refs = {}
    for item in local:
        key = item["bom-ref"]
        require(key == old or key.startswith(old + " bin-target-"), "unknown local component")
        stable = "git-tree:" + tree + "#" + identity + key[len(old):]
        refs[key] = uuid.uuid5(uuid.NAMESPACE_URL, stable).urn
    require(len(refs) == len(local), "ambiguous local component")
    components = {v["bom-ref"] for v in doc["components"]}
    require(len(components) == len(doc["components"]) and
            not components.intersection(refs.values()), "non-unique component")
    graph = doc["dependencies"]
    require(any(edge["ref"] == old for edge in graph), "missing root dependency")
    for item in local:
        item["bom-ref"] = refs[item["bom-ref"]]
    for edge in graph:
        edge["ref"] = refs.get(edge["ref"], edge["ref"])
        if "dependsOn" in edge:
            edge["dependsOn"] = [refs.get(key, key) for key in edge["dependsOn"]]
        require({edge["ref"], *edge.get("dependsOn", [])} <= components.union(refs.values()),
                "dangling dependency")
    data[sbom] = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    require(b"path+file:///" not in data[sbom], "local SBOM path")
    print(tree, identity, component["bom-ref"], len(graph))
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    for name in names:
        if name != record:
            writer.writerow((name, digest(data[name]), len(data[name])))
    writer.writerow((record, "", ""))
    data[record] = output.getvalue().encode()
    require(all(b"/workspace/" not in b and str(root).encode() not in b for b in data.values()),
            "workspace path still present")
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / raw.name, "x") as result:
        for entry in entries:
            result.writestr(entry, data[entry.filename])


if __name__ == "__main__":
    finalize(Path(sys.argv[1]), Path(sys.argv[2]))
