#!/usr/bin/env python3
"""ELF preflight for DioLlama runs (DioLlama SDK specification, sections 6, 7.1, 9.1).

Reads the .diollama build records, the .diollama.npu profile records and the
.diollama.isa extension records from an ELF64 little-endian binary and
compares them with the runner's settings. On an accelerator design
(--isa-record) it says how the ELF runs there, and --accelerator-json records
that as the "isa" entry of the run's accelerator.json. Stdlib only.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dio_npu_config as npu_config

SUPPORTED_SDK_MAJOR = 1
BUILD_MAGIC = b"DIOLLAMA"
BUILD_RECORD = struct.Struct("<8sII")
NPU_RECORD_V1_0 = struct.Struct("<8s14I8x")
NPU_RECORD = struct.Struct("<8s" + "I" * len(npu_config.RECORD_FIELDS) + "12x")
ISA_RECORD = struct.Struct(f"<8sII{npu_config.ISA_REVISION_BYTES}s")


class PreflightError(Exception):
    def __init__(self, field, expected, actual):
        super().__init__(f"preflight mismatch: {field}: expected {expected}, actual {actual}")
        self.field, self.expected, self.actual = field, expected, actual


def _section_data(elf_path, name):
    """Concatenated bytes of every ELF64-LE section called name, or None if there is none."""
    with open(elf_path, "rb") as fh:
        blob = fh.read()
    if blob[:4] != b"\x7fELF" or len(blob) < 64 or blob[4] != 2 or blob[5] != 1:
        raise PreflightError("elf", "ELF64 little-endian", elf_path)
    (shoff,) = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    if shoff == 0 or shnum == 0:
        return None
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    strtab = headers[shstrndx]
    names = blob[strtab[4] : strtab[4] + strtab[5]]
    found = []
    for sh_name, sh_type, _flags, _addr, offset, size in headers:
        end = names.find(b"\0", sh_name)
        if names[sh_name:end] == name.encode() and sh_type != 8:
            found.append(blob[offset : offset + size])
    return b"".join(found) if found else None


def _records(data, name, record):
    if data is None:
        return None
    if not data or len(data) % record.size:
        raise PreflightError(name, f"a multiple of {record.size} bytes", f"{len(data)} bytes")
    chunks = [data[i : i + record.size] for i in range(0, len(data), record.size)]
    if any(chunk != chunks[0] for chunk in chunks):
        raise PreflightError(name, "identical records in every translation unit", "differing records (mixed TUs)")
    return record.unpack(chunks[0])


def read_build_info(elf_path):
    """{'sdk_version', 'instrumentation'} from section .diollama, or None for a non-SDK binary."""
    rec = _records(_section_data(elf_path, ".diollama"), ".diollama", BUILD_RECORD)
    if rec is None:
        return None
    if rec[0] != BUILD_MAGIC:
        raise PreflightError(".diollama magic", BUILD_MAGIC, rec[0])
    if rec[2] not in (0, 1):
        raise PreflightError(".diollama instrumentation", "0 or 1", rec[2])
    return {"sdk_version": rec[1], "instrumentation": rec[2]}


def read_npu_profile(elf_path):
    """Dict of npu_config.RECORD_FIELDS from section .diollama.npu, or None."""
    data = _section_data(elf_path, ".diollama.npu")
    # Ten legacy records and nine current records have the same byte count.
    legacy = data and len(data) >= 12 and struct.unpack_from("<I", data, 8)[0] == 0x00010000
    rec = _records(data, ".diollama.npu", NPU_RECORD_V1_0 if legacy else NPU_RECORD)
    if rec is None:
        return None
    if rec[0] != npu_config.NPU_MAGIC:
        raise PreflightError(".diollama.npu magic", npu_config.NPU_MAGIC, rec[0])
    profile = dict(zip(npu_config.RECORD_FIELDS, rec[1:]))
    profile.setdefault("precision", npu_config.PRECISION_CODES["int8"])
    return profile


def read_isa_revision(elf_path):
    """The ISA revision the ELF is built for: its .diollama.isa record, else the base revision of
    its .diollama.npu record, or None when it has neither."""
    profile = read_npu_profile(elf_path)
    rec = _records(_section_data(elf_path, ".diollama.isa"), ".diollama.isa", ISA_RECORD)
    if profile is None:
        if rec is not None:
            raise PreflightError(".diollama.npu", "a profile record beside .diollama.isa", "none")
        return None
    base = npu_config.ISA_NAMES.get(profile["isa_revision"])
    if base is None:
        raise PreflightError("isa_revision", f"one of {sorted(npu_config.ISA_NAMES)}", profile["isa_revision"])
    if rec is None:
        return base
    magic, version, size, text = rec
    if magic != npu_config.ISA_MAGIC:
        raise PreflightError(".diollama.isa magic", npu_config.ISA_MAGIC, magic)
    if version != npu_config.ISA_RECORD_VERSION:
        raise PreflightError(".diollama.isa version", npu_config.ISA_RECORD_VERSION, version)
    revision = text[:size].decode("ascii", "replace")
    if not 0 < size < len(text) or text[size:].strip(b"\0") or not revision.startswith(base + "@"):
        raise PreflightError(".diollama.isa revision", f"a NUL-padded extension of {base}", text.rstrip(b"\0"))
    return revision


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _legacy(elf_path, isa, legacy_sha256):
    """The run of an ELF without NPU records on a design, which the runner matched to its build."""
    if legacy_sha256 is None:
        raise PreflightError(".diollama.npu", f"a profile record for {isa['revision']}", "none")
    if isa["class"] not in ("A", "C", "E"):
        raise PreflightError("legacy-compatible class", "A, C or E", isa["class"])
    digest = _sha256(elf_path)
    if digest != legacy_sha256:
        raise PreflightError("legacy-compatible sha256", legacy_sha256, digest)
    if isa["class"] == "E":  # the build it was matched to is one for this revision's command bits
        return {"execution": "exact", "elfRevision": isa["revision"], "deviceRevision": isa["revision"],
                "elfSha256": digest}
    return {"execution": "legacy-compatible", "elfRevision": None, "deviceRevision": isa["revision"],
            "elfSha256": digest}


def check(elf_path, instrumentation, npu, isa=None, legacy_sha256=None):
    """Raise PreflightError unless the ELF agrees with the runner.

    npu is the runner's effective profile (npu_config.CONFIG_FIELDS, ints) or
    None when the runner has no NPU to compare; protocol_version is not a
    runner value and is only checked for a supported major.

    isa is the device's ISA revision record (npu_config.isa_record) when it runs
    an accelerator design. The ELF must then be built for that revision or for one
    in compatibleWith, and the result is the run's record of it: {"execution":
    "exact" or "compatible", "elfRevision", "deviceRevision"}. An ELF without NPU
    records runs on a class A or C design only as "legacy-compatible", and on a class E
    one as "exact", when legacy_sha256 is its sha256: the runner gives it after matching
    the ELF to the build that made it, for class E one with the design's command bits. Without isa the result is None, and an ELF built for an
    extension revision is refused.
    """
    info = read_build_info(elf_path)
    elf_on = bool(info and info["instrumentation"])
    if elf_on != instrumentation:
        raise PreflightError("instrumentation", "on" if elf_on else "off", "on" if instrumentation else "off")
    if info and info["sdk_version"] >> 16 != SUPPORTED_SDK_MAJOR:
        raise PreflightError("sdk_version major", SUPPORTED_SDK_MAJOR, info["sdk_version"] >> 16)
    profile = read_npu_profile(elf_path)
    if profile is None:
        read_isa_revision(elf_path)
        return None if isa is None else _legacy(elf_path, isa, legacy_sha256)
    if profile["protocol_version"] >> 16 != SUPPORTED_SDK_MAJOR:
        raise PreflightError("protocol_version major", SUPPORTED_SDK_MAJOR, profile["protocol_version"] >> 16)
    if npu is not None:
        for name in npu_config.CONFIG_FIELDS:
            actual = npu.get(name)
            if actual != profile[name]:
                raise PreflightError(name, profile[name], "missing" if actual is None else actual)
    if isa is None and _section_data(elf_path, ".diollama.isa") is None:
        return None
    revision = read_isa_revision(elf_path)
    device = isa or {"revision": npu_config.ISA_NAMES[profile["isa_revision"]], "compatibleWith": []}
    found = npu_config.execution(device, revision)
    if found is None:
        raise PreflightError("isa revision", " or ".join([device["revision"], *device["compatibleWith"]]), revision)
    return None if isa is None else {"execution": found, "elfRevision": revision, "deviceRevision": isa["revision"]}


def record_execution(path, execution):
    """Make execution the "isa" entry of the run file at path (accelerator.json), keeping its other entries."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    data["isa"] = execution
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check an ELF's DioLlama records against runner settings")
    ap.add_argument("elf")
    ap.add_argument("--instrumentation", choices=("on", "off"), help="runner setting (default: the ELF's own)")
    ap.add_argument("--npu-config", help="gem5 config.json holding the runner's effective NPU profile")
    ap.add_argument("--isa-record", metavar="FILE", help="the device's ISA revision record (JSON) on an accelerator design")
    ap.add_argument("--legacy-sha256", metavar="SHA256", help="accept this ELF without NPU records (the runner matched it to its build)")
    ap.add_argument("--accelerator-json", metavar="FILE", help="record the accepted execution in this run file")
    args = ap.parse_args(argv)
    if (args.legacy_sha256 or args.accelerator_json) and not args.isa_record:
        ap.error("--legacy-sha256 and --accelerator-json need --isa-record")
    if args.legacy_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.legacy_sha256):
        ap.error("--legacy-sha256 takes 64 lowercase hex digits")
    try:
        if args.instrumentation:
            instrumentation = args.instrumentation == "on"
        else:
            info = read_build_info(args.elf)
            instrumentation = bool(info and info["instrumentation"])
        npu = npu_config.build_config(args.npu_config) if args.npu_config else None
        isa = None
        if args.isa_record:
            with open(args.isa_record, encoding="utf-8") as fh:
                isa = npu_config.isa_record(json.load(fh))
        found = check(args.elf, instrumentation, npu, isa, args.legacy_sha256)
        if args.accelerator_json:
            record_execution(args.accelerator_json, found)
    except (PreflightError, ValueError, OSError) as err:
        print(f"dio_preflight: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
