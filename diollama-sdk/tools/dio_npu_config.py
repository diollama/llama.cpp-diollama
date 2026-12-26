#!/usr/bin/env python3
"""Generate diollama_npu_config.h from one NPU hardware profile.

Source is either a gem5 config.json (system.gemmini section) or explicit
--set key=value options (they override the file). The checks port
NpuConfig::validate_gemmini (simulator/npu/include/npu/NpuConfig.h); the
derived local-address layout ports LocalAddressLayout::from
(simulator/npu/src/isa/Decoder.cc). See the DioLlama SDK specification, section 7.1.

--extension adds the commands an accelerator design gives the base ISA: per
command a funct7 constant and its field layout, a static inline encoder, and
for RISC-V a typed wrapper that issues it with .insn, plus a .diollama.isa
record naming the extension revision next to the unchanged .diollama.npu
record. The file is {"revision": "<base>@<sha256>", "commands": [{"name",
"funct7", "fields": [{"name", "reg", "low", "width"}]}]}, as Studio exports
it for a design. isa_record() and execution() are the revision rules both
tools share: a device runs ELFs built for its own revision, and for the
revisions its build verified in compatibleWith.
"""

import argparse
import json
import re
import sys

PROTOCOL_VERSION = 0x00010001
ISA_GEMMINI_AISA_V1 = 1
NPU_MAGIC = b"DIONPU\0\0"

# Order of the uint32 fields in the .diollama.npu record, after the magic.
RECORD_FIELDS = (
    "protocol_version", "isa_revision", "input_bits", "array_output_bits", "accumulator_bits", "dim",
    "spad_banks", "spad_bank_rows", "acc_banks", "acc_rows", "dma_max_bytes", "dma_bus_bits", "dataflow",
    "wired_hart", "precision",
)
CONFIG_FIELDS = RECORD_FIELDS[1:]
DATAFLOW_CODES = {"both": 0, "ws": 1, "os": 2}
PRECISION_CODES = {"int8": 0, "fp32": 1, "fp16": 2, "bf16": 3}
BRIDGE_TYPES = ("NpuBridge", "GemminiRocc")
# Base revisions by the .diollama.npu isa_revision ID that records them.
ISA_NAMES = {ISA_GEMMINI_AISA_V1: "GemminiAisaV1"}
# The 128-byte .diollama.isa record: magic, version, revision length, NUL-padded revision.
ISA_MAGIC = b"DIOISA\0\0"
ISA_RECORD_VERSION = 1
ISA_REVISION_BYTES = 112
# GemminiAisaV1 funct7 values (section 7.2): base commands 0-22 and COUNTER.
BASE_FUNCT7 = frozenset(range(23)) | {126}
_REVISION = re.compile(r"([A-Za-z][A-Za-z0-9]*)@[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# A field name becomes a C and C++ parameter: keywords and the parameter types are taken.
_RESERVED = frozenset("""
    auto break case char const continue default do double else enum extern float for goto if inline
    int long register restrict return short signed sizeof static struct switch typedef union unsigned
    void volatile while alignas alignof and and_eq asm bitand bitor bool catch char8_t char16_t
    char32_t class compl concept consteval constexpr constinit const_cast co_await co_return co_yield
    decltype delete dynamic_cast explicit export false friend mutable namespace new noexcept not
    not_eq nullptr operator or or_eq private protected public reinterpret_cast requires static_assert
    static_cast template this thread_local throw true try typeid typename typeof typeof_unqual using
    virtual wchar_t xor xor_eq uint8_t uint16_t uint32_t uint64_t
""".split())
# Names diollama_npu.h and this header already define.
_SDK_NAMES = frozenset({"dio_npu_issue", "dio_npu_issue_rd", "dio_npu_fence", "dio_npu_record_",
                        "dio_npu_isa_record_"})


def _pow2(value):
    return value != 0 and value & (value - 1) == 0


def validate_gemmini(cfg):
    """Raise ValueError like NpuConfig::validate_gemmini; cfg uses int dataflow."""
    if cfg["isa_revision"] != ISA_GEMMINI_AISA_V1:
        raise ValueError("Missing or unknown ISA revision / GemminiDevice needs a Gemmini configuration")
    ib, ob, ab = cfg["input_bits"], cfg["array_output_bits"], cfg["accumulator_bits"]
    precision = cfg["precision"]
    if precision not in PRECISION_CODES.values():
        raise ValueError(f"Invalid precision {precision!r}")
    if precision != PRECISION_CODES["int8"]:
        width = 32 if precision == PRECISION_CODES["fp32"] else 16
        if (ib, ob, ab) != (width, width, 32):
            raise ValueError("Floating-point precision fixes the element widths")
        if width == 16 and cfg["dataflow"] != DATAFLOW_CODES["ws"]:
            raise ValueError("FP16 and BF16 need the WS dataflow")
    if not (0 < ib <= 32 and 0 < ob <= 64 and 0 < ab <= 64 and ab % 8 == 0 and ob <= ab):
        raise ValueError("Invalid integer precision geometry")
    dim = cfg["dim"]
    if not (2 <= dim <= 65535 and _pow2(dim)):
        raise ValueError("Invalid array dimension")
    if dim * ib % 8:
        raise ValueError("Packed SPAD row must be whole bytes")
    sb, sr = cfg["spad_banks"], cfg["spad_bank_rows"]
    if sb < 2 or not _pow2(sb) or not _pow2(sr):
        raise ValueError("Invalid scratchpad geometry")
    ab_, ar = cfg["acc_banks"], cfg["acc_rows"]
    if ab_ < 2 or not _pow2(ab_) or not _pow2(ar) or ar % ab_ or not _pow2(ar // ab_):
        raise ValueError("Invalid accumulator geometry")
    if sr < dim or ar // ab_ < dim:
        raise ValueError("Bank cannot hold a full tile")
    if sb * sr > 1 << 25 or ar > 1 << 25:
        raise ValueError("Local address width overflow")
    dmax, bus = cfg["dma_max_bytes"], cfg["dma_bus_bits"]
    if not _pow2(dmax) or bus == 0 or bus % 8 or not _pow2(bus // 8) or dmax < bus // 8:
        raise ValueError("Invalid DMA geometry")
    if cfg["dataflow"] not in DATAFLOW_CODES.values():
        raise ValueError("Invalid dataflow")
    if ib % 8:
        raise ValueError("GemminiDevice requires byte-aligned input elements")
    if dmax < (dim * ib + 7) // 8 or dmax > 32768:
        raise ValueError("Gemmini DMA max bytes must fit a SPAD row and the ISA column field")
    if not 0 <= cfg["wired_hart"] <= 0xFFFFFFFF:
        raise ValueError("Invalid wired hart")


def derived_layout(cfg):
    """spad_rows, local data bits, garbage bit exactly like LocalAddressLayout::from."""
    spad_rows = cfg["spad_banks"] * cfg["spad_bank_rows"]
    data_bits = max(spad_rows.bit_length() - 1, cfg["acc_rows"].bit_length() - 1)
    return {"spad_rows": spad_rows, "local_data_bits": data_bits, "local_garbage_bit": data_bits}


def _dataflow(value):
    if isinstance(value, str) and value.lower() in DATAFLOW_CODES:
        return DATAFLOW_CODES[value.lower()]
    try:
        code = int(value)
    except (TypeError, ValueError):
        code = -1
    if code not in DATAFLOW_CODES.values():
        raise ValueError(f"Invalid dataflow {value!r} (both/ws/os or 0/1/2)")
    return code


def find_gemmini_section(tree):
    """system.gemmini if present, else the first NpuBridge/GemminiRocc object that has a dim."""
    section = tree.get("system", {}).get("gemmini") if isinstance(tree.get("system"), dict) else None
    if isinstance(section, dict):
        return section
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("type") in BRIDGE_TYPES and "dim" in node:
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    raise ValueError("no system.gemmini (NpuBridge/GemminiRocc) section in config")


def config_from_gem5(path):
    with open(path, encoding="utf-8") as fh:
        section = find_gemmini_section(json.load(fh))
    cfg = {"isa_revision": section.get("isa_revision", ISA_GEMMINI_AISA_V1), "wired_hart": section.get("host_context", 0)}
    cfg["precision"] = section.get("precision", "int8")
    for name in CONFIG_FIELDS:
        if name not in cfg:
            if name not in section:
                raise ValueError(f"config section lacks {name}")
            cfg[name] = section[name]
    return cfg


def build_config(config_path=None, overrides=None):
    """Return a validated int-valued config dict (CONFIG_FIELDS)."""
    raw = config_from_gem5(config_path) if config_path else {"precision": "int8"}
    raw.update(overrides or {})
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    cfg = {}
    for name in CONFIG_FIELDS:
        value = raw[name]
        if name == "precision":
            value = PRECISION_CODES.get(str(value).lower(), str(value))
        cfg[name] = _dataflow(value) if name == "dataflow" else int(value)
    validate_gemmini(cfg)
    return cfg


def isa_record(value):
    """Check a device's ISA revision record {base, revision, class, compatibleWith}; return it.

    Class D revisions run no ELF, and class E ones only those built for them. compatibleWith
    lists the revisions whose ELFs the device runs besides its own: only a build of this revision that passed the base regression gate
    lists one (section 7.1), so the record comes from that build, never from an ELF.
    """
    keys = ("base", "revision", "class", "compatibleWith")
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("an ISA record has exactly base, revision, class and compatibleWith")
    base, revision, category, compatible = (value[key] for key in keys)
    if not all(isinstance(name, str) and name for name in (base, revision)):
        raise ValueError("ISA record base and revision must be names")
    if category not in ("A", "B", "C", "E"):
        raise ValueError(f"ISA record class {category!r}: ELFs run on class A, B, C or E revisions only")
    if not isinstance(compatible, list) or not all(isinstance(name, str) and name for name in compatible):
        raise ValueError("ISA record compatibleWith must list revision names")
    if category == "E" and compatible:
        raise ValueError("a class E revision encodes base commands its own way: no other revision's ELFs run on it")
    return {"base": base, "revision": revision, "class": category, "compatibleWith": list(compatible)}


def execution(isa, revision):
    """How the device of ISA record isa runs an ELF built for revision: exact, compatible or None."""
    if revision == isa["revision"]:
        return "exact"
    return "compatible" if revision in isa["compatibleWith"] else None


def _identifier(name, what, parameter=False):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"{what} {name!r}: use a letter, then letters, digits and _")
    if parameter and (name in _RESERVED or name.lower().startswith("dio_")):
        raise ValueError(f"{what} {name!r} is a reserved C name")
    return name


def load_extension(value, cfg):
    """Check an ISA extension of cfg's base revision (see the module doc) and return it."""
    base = ISA_NAMES[cfg["isa_revision"]]
    if not isinstance(value, dict) or set(value) != {"revision", "commands"}:
        raise ValueError("an extension has exactly a revision and commands")
    revision, commands = value["revision"], value["commands"]
    found = _REVISION.fullmatch(revision) if isinstance(revision, str) else None
    if found is None or found[1] != base:
        raise ValueError(f"extension revision {revision!r}: expected {base}@<sha256>")
    if not isinstance(commands, list) or not commands:
        raise ValueError("an extension lists its new commands")
    checked, taken = [], set(BASE_FUNCT7)
    for command in commands:
        if not isinstance(command, dict) or set(command) != {"name", "funct7", "fields"}:
            raise ValueError("a command has exactly a name, funct7 and fields")
        name, funct7 = _identifier(command["name"], "command"), command["funct7"]
        if type(funct7) is not int or not 0 <= funct7 <= 127 or funct7 in taken:
            raise ValueError(f"{name}: funct7 {funct7!r} is no free value in 0..127")
        taken.add(funct7)
        if not isinstance(command["fields"], list):
            raise ValueError(f"{name}: fields must be a list")
        fields = []
        for field in command["fields"]:
            if not isinstance(field, dict) or set(field) != {"name", "reg", "low", "width"}:
                raise ValueError(f"{name}: a field has exactly a name, reg, low and width")
            label = _identifier(field["name"], f"{name} field", parameter=True)
            reg, low, width = field["reg"], field["low"], field["width"]
            if reg not in ("rs1", "rs2") or type(low) is not int or type(width) is not int \
                    or low < 0 or width < 1 or low + width > 64:
                raise ValueError(f"{name}.{label}: expected bits of rs1 or rs2 within 64")
            if any(f["reg"] == reg and f["low"] < low + width and low < f["low"] + f["width"] for f in fields):
                raise ValueError(f"{name}.{label} overlaps another field")
            fields.append({"name": label, "reg": reg, "low": low, "width": width})
        checked.append({"name": name, "funct7": funct7, "fields": fields})
    return {"revision": revision, "commands": checked}


def _extension_lines(extension, defined):
    """Header lines of a checked extension; defined holds the names the header already uses."""
    names = set(defined) | _SDK_NAMES

    def claim(symbol):
        if symbol in names:
            raise ValueError(f"generated name {symbol} is taken: rename a command or field")
        names.add(symbol)
        return symbol

    revision = extension["revision"]
    lines = [
        "/* ISA extension (section 7.1): the design's new commands. Each encoder keeps the low width bits of every field. */",
        f'#define {claim("DIO_NPU_EXTENSION_REVISION")} "{revision}"',
    ]
    encoders, wrappers = [], []
    for command in extension["commands"]:
        name, funct7, fields = command["name"], command["funct7"], command["fields"]
        bits = "".join(f"; {f['name']} {f['reg']}[{f['low'] + f['width'] - 1}:{f['low']}]" for f in fields)
        lines += ["", f"/* {name}: funct7 {funct7}{bits} */", f"#define {claim(f'DIO_NPU_CMD_{name.upper()}')} {funct7}"]
        for f in fields:
            stem = f"DIO_NPU_{name.upper()}_{f['name'].upper()}"
            lines += [f"#define {claim(stem + '_RS')} {f['reg'][-1]}", f"#define {claim(stem + '_LOW')} {f['low']}",
                      f"#define {claim(stem + '_WIDTH')} {f['width']}"]
        params = ", ".join(
            f"{next(f'uint{n}_t' for n in (8, 16, 32, 64) if f['width'] <= n)} {f['name']}" for f in fields)
        args = ", ".join(f["name"] for f in fields)
        encode = claim(f"dio_npu_encode_{name.lower()}")
        encoders += ["", f"static inline struct dio_npu_operands {encode}({params or 'void'})", "{",
                     "    struct dio_npu_operands dio_op_ = {0, 0};"]
        encoders += [f"    dio_op_.{f['reg']} |= ((uint64_t){f['name']} & UINT64_C({(1 << f['width']) - 1:#x})) << {f['low']};"
                     for f in fields]
        encoders += ["    return dio_op_;", "}"]
        wrappers += ["", f"static inline void {claim(f'dio_npu_{name.lower()}')}({params or 'void'})", "{",
                     f"    const struct dio_npu_operands dio_op_ = {encode}({args});",
                     f'    __asm__ volatile(".insn r 0x7b, 3, {funct7}, x0, %0, %1"',
                     '                     : : "r"(dio_op_.rs1), "r"(dio_op_.rs2) : "memory");', "}"]
    magic = ", ".join(f"'{chr(byte)}'" if byte else "0" for byte in ISA_MAGIC)
    return lines + [
        "", "struct dio_npu_operands {", "    uint64_t rs1;", "    uint64_t rs2;", "};", *encoders, "",
        "#if defined(__riscv)",
        "/* Posted commands (section 7.2): custom-3, funct3=3 (xd=0, xs1=1, xs2=1), rd=x0. */", *wrappers, "",
        "struct dio_npu_isa_record {",
        "    char magic[8];",
        "    uint32_t version;",
        "    uint32_t revision_bytes;",
        f"    char revision[{ISA_REVISION_BYTES}]; /* NUL padded (128 bytes) */",
        "};",
        "static const struct dio_npu_isa_record __attribute__((used, section(\".diollama.isa\"), aligned(8)))",
        "dio_npu_isa_record_ = {",
        f"    {{{magic}}},",
        f"    {ISA_RECORD_VERSION}, {len(revision)},",
        f'    "{revision}",',
        "};",
        "#endif",
        "",
    ]


def render_header(cfg, extension=None):
    """The header for cfg; extension, as load_extension returns it, adds a design's commands."""
    layout = derived_layout(cfg)
    lines = [
        "/* Generated by dio_npu_config.py; do not edit. DioLlama SDK specification, section 7.1. */",
        "#ifndef DIOLLAMA_NPU_CONFIG_H",
        "#define DIOLLAMA_NPU_CONFIG_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define DIO_NPU_PROTOCOL_VERSION UINT32_C({PROTOCOL_VERSION:#010x})",
    ]
    for name in CONFIG_FIELDS:
        lines.append(f"#define DIO_NPU_{name.upper()} {cfg[name]}")
    lines += [
        "#define DIO_NPU_DATAFLOW_BOTH 0",
        "#define DIO_NPU_DATAFLOW_WS 1",
        "#define DIO_NPU_DATAFLOW_OS 2",
    ]
    for name, code in PRECISION_CODES.items():
        lines.append(f"#define DIO_NPU_PRECISION_{name.upper()} {code}")
    for name, value in layout.items():
        lines.append(f"#define DIO_NPU_{name.upper()} {value}")
    fields = ", ".join(f"DIO_NPU_{n.upper()}" for n in RECORD_FIELDS[1:])
    lines += [
        "",
        "#if defined(__riscv)",
        "struct dio_npu_record {",
        "    char magic[8];",
        f"    uint32_t f[{len(RECORD_FIELDS) + 3}]; /* RECORD_FIELDS order, then zero padding (80 bytes) */",
        "};",
        "static const struct dio_npu_record __attribute__((used, section(\".diollama.npu\"), aligned(8)))",
        "dio_npu_record_ = {",
        "    {'D', 'I', 'O', 'N', 'P', 'U', 0, 0},",
        f"    {{DIO_NPU_PROTOCOL_VERSION, {fields}, 0, 0, 0}},",
        "};",
        "#endif",
        "",
    ]
    if extension is not None:
        lines += _extension_lines(extension, {line.split()[1] for line in lines if line.startswith("#define ")})
    lines += ["#endif /* DIOLLAMA_NPU_CONFIG_H */", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument("--config", help="gem5 config.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="explicit field (overrides)")
    ap.add_argument("--extension", metavar="FILE", help="ISA extension of an accelerator design (JSON)")
    ap.add_argument("-o", "--output", default="diollama_npu_config.h")
    args = ap.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or key not in CONFIG_FIELDS:
            ap.error(f"--set {item!r}: expected KEY=VALUE with KEY in {', '.join(CONFIG_FIELDS)}")
        overrides[key] = value
    try:
        cfg = build_config(args.config, overrides)
        extension = None
        if args.extension:
            with open(args.extension, encoding="utf-8") as fh:
                extension = load_extension(json.load(fh), cfg)
        text = render_header(cfg, extension)
    except (ValueError, OSError) as err:
        print(f"dio_npu_config: {err}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
