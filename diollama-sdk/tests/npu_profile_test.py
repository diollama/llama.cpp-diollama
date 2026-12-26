import contextlib
import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import dio_npu_config as cfgmod
import dio_preflight as pf

GEMMINI = {
    "type": "GemminiRocc", "dim": 32, "input_bits": 8, "array_output_bits": 20, "accumulator_bits": 32,
    "spad_banks": 4, "spad_bank_rows": 4096, "acc_banks": 2, "acc_rows": 1024, "dma_max_bytes": 64,
    "dma_bus_bits": 128, "dataflow": "ws", "host_context": 0,
}


def build_record(sdk=0x00010000, instr=1):
    return struct.pack("<8sII", b"DIOLLAMA", sdk, instr)


def npu_record(cfg, protocol=0x00010001):
    vals = [protocol] + [cfg[n] for n in cfgmod.CONFIG_FIELDS] + [0, 0, 0]
    return struct.pack("<8s" + "I" * len(vals), cfgmod.NPU_MAGIC, *vals)


DESIGN = "GemminiAisaV1@" + "3f" * 32
EXTENSION = {"revision": DESIGN, "commands": [
    {"name": "REQUANT", "funct7": 31, "fields": [
        {"name": "src", "reg": "rs1", "low": 0, "width": 32}, {"name": "scale", "reg": "rs1", "low": 32, "width": 32},
        {"name": "dst", "reg": "rs2", "low": 0, "width": 32}, {"name": "rows", "reg": "rs2", "low": 32, "width": 16},
        {"name": "relu", "reg": "rs2", "low": 48, "width": 1}]},
    {"name": "Probe", "funct7": 38, "fields": []},
]}
CLASS_C = {"base": "GemminiAisaV1", "revision": DESIGN, "class": "C", "compatibleWith": []}
VERIFIED = {**CLASS_C, "compatibleWith": ["GemminiAisaV1"]}


def isa_record(revision, version=1):
    return struct.pack("<8sII112s", b"DIOISA\0\0", version, len(revision), revision.encode())


def make_elf(sections):
    """Minimal ELF64-LE with the given {name: bytes} sections."""
    names = b"\0"
    offsets = {}
    for name in [*sections, ".shstrtab"]:
        offsets[name] = len(names)
        names += name.encode() + b"\0"
    body = b"\0" * 64
    placed = {}
    for name, data in {**sections, ".shstrtab": names}.items():
        placed[name] = (len(body), len(data))
        body += data
    shoff = len(body)
    body += b"\0" * 64
    for name in [*sections, ".shstrtab"]:
        off, size = placed[name]
        body += struct.pack("<IIQQQQIIQQ", offsets[name], 1, 0, 0, off, size, 0, 0, 1, 0)
    header = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    header += struct.pack("<HHIQQQIHHHHHH", 1, 243, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sections) + 2, len(sections) + 1)
    return header + body[64:]


class ElfCase(unittest.TestCase):
    def elf(self, sections):
        fd, path = tempfile.mkstemp(suffix=".elf")
        self.addCleanup(os.unlink, path)
        with os.fdopen(fd, "wb") as fh:
            fh.write(make_elf(sections))
        return path

    def cfg(self, **kw):
        return cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                          "wired_hart": 0, **kw})


class DerivedConstants(unittest.TestCase):
    def test_dim32(self):
        cfg = cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                         "wired_hart": 0})
        d = cfgmod.derived_layout(cfg)
        # spad 4*4096 = 16384 rows = 2^14; acc 1024 rows = 2^10; data bits = max(14, 10)
        self.assertEqual(d, {"spad_rows": 16384, "local_data_bits": 14, "local_garbage_bit": 14})
        self.assertEqual(cfg["dataflow"], 1)

    def test_acc_dominates(self):
        cfg = cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                         "wired_hart": 0, "acc_rows": 1 << 16})
        self.assertEqual(cfgmod.derived_layout(cfg)["local_data_bits"], 16)

    def test_gem5_json_and_header(self):
        tree = {"system": {"gemmini": {**GEMMINI, "host_context": 2}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(tree, fh)
            cfg = cfgmod.build_config(path)
            out = os.path.join(tmp, "h.h")
            self.assertEqual(cfgmod.main(["--config", path, "-o", out]), 0)
            with open(out, encoding="utf-8") as fh:
                text = fh.read()
        self.assertEqual(cfg["wired_hart"], 2)
        self.assertIn("#define DIO_NPU_WIRED_HART 2", text)
        self.assertIn("#define DIO_NPU_LOCAL_GARBAGE_BIT 14", text)
        self.assertIn("#define DIO_NPU_DATAFLOW 1", text)
        self.assertIn("#define DIO_NPU_PRECISION 0\n", text)

    def test_validation_rejects(self):
        base = {k: v for k, v in GEMMINI.items() if k != "type"}
        for bad in ({"dim": 24}, {"input_bits": 4}, {"acc_banks": 1}, {"spad_bank_rows": 16},
                    {"dma_bus_bits": 12}, {"dma_max_bytes": 16}, {"array_output_bits": 40}, {"dataflow": "x"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                cfgmod.build_config(None, {**base, "isa_revision": 1, "wired_hart": 0, **bad})
        with self.assertRaises(ValueError):
            cfgmod.build_config(None, {**base, "isa_revision": 2, "wired_hart": 0})


class Preflight(ElfCase):
    def test_float_headers(self) -> None:
        for code, name, width, flow in ((1, "fp32", 32, "both"), (2, "fp16", 16, "ws"), (3, "bf16", 16, "ws")):
            cfg = self.cfg(precision=name, input_bits=width, array_output_bits=width, dataflow=flow, dim=16)
            header = cfgmod.render_header(cfg)
            self.assertIn(f"#define DIO_NPU_PRECISION {code}\n", header)
            self.assertIn(f"#define DIO_NPU_PRECISION_{name.upper()} {code}\n", header)
            self.assertIn("#define DIO_NPU_PRECISION_INT8 0\n", header)
            self.assertIn("#define DIO_NPU_PROTOCOL_VERSION UINT32_C(0x00010001)", header)

    def test_float_widths_and_dataflow(self) -> None:
        for name in ("fp32", "fp16", "bf16"):
            with self.assertRaisesRegex(ValueError, "Floating-point precision fixes the element widths"):
                self.cfg(precision=name)
        for name in ("fp16", "bf16"):
            for flow in ("both", "os"):
                with self.assertRaisesRegex(ValueError, "FP16 and BF16 need the WS dataflow"):
                    self.cfg(precision=name, input_bits=16, array_output_bits=16, dataflow=flow)

    def test_v1_0_profile_defaults_to_int8(self) -> None:
        record = struct.pack("<8s16I", b"DIONPU\0\0", 0x10000, 1, 8, 20, 32, 32, 4, 4096, 2, 1024, 64, 128, 1, 2, 0, 0)
        path = self.elf({".diollama.npu": record * 10})
        profile = pf.read_npu_profile(path)
        if profile is None:
            self.fail("missing v1.0 NPU profile")
        self.assertEqual(profile["precision"], 0)
        pf.check(path, False, self.cfg(wired_hart=2))

    def test_same_width_precision_mismatch(self) -> None:
        cfg = self.cfg(precision="fp16", input_bits=16, array_output_bits=16)
        path = self.elf({".diollama.npu": npu_record(cfg) * 9})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "precision": 3})
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual), ("precision", 2, 3))

    def test_absent_and_legacy(self):
        path = self.elf({".text": b"\0" * 4})
        self.assertIsNone(pf.read_build_info(path))
        self.assertIsNone(pf.read_npu_profile(path))
        pf.check(path, False, None)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, True, None)
        self.assertEqual(ctx.exception.field, "instrumentation")

    def test_build_info_and_instrumentation(self):
        path = self.elf({".diollama": build_record() * 3})
        self.assertEqual(pf.read_build_info(path), {"sdk_version": 0x10000, "instrumentation": 1})
        pf.check(path, True, None)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, None)
        self.assertEqual((ctx.exception.expected, ctx.exception.actual), ("on", "off"))

    def test_mixed_records_rejected(self):
        path = self.elf({".diollama": build_record(instr=1) + build_record(instr=0)})
        with self.assertRaisesRegex(pf.PreflightError, "differing records"):
            pf.read_build_info(path)

    def test_unsupported_major(self):
        path = self.elf({".diollama": build_record(sdk=0x00020000, instr=0)})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, None)
        self.assertEqual(ctx.exception.field, "sdk_version major")

    def test_npu_match_and_mismatch(self):
        cfg = ElfCase.cfg(self)
        path = self.elf({".diollama.npu": npu_record(cfg) * 2})
        profile = pf.read_npu_profile(path)
        if profile is None:
            self.fail("missing NPU profile")
        self.assertEqual({k: profile[k] for k in cfgmod.CONFIG_FIELDS}, cfg)
        pf.check(path, False, cfg)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "dim": 16})
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual), ("dim", 32, 16))
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "wired_hart": 1})
        self.assertEqual(ctx.exception.field, "wired_hart")

    def test_npu_protocol_major(self):
        cfg = ElfCase.cfg(self)
        path = self.elf({".diollama.npu": npu_record(cfg, protocol=0x00020000)})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, cfg)
        self.assertEqual(ctx.exception.field, "protocol_version major")

    def test_not_elf(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.unlink, path)
        os.write(fd, b"hello" * 20)
        os.close(fd)
        with self.assertRaises(pf.PreflightError):
            pf.read_build_info(path)


class ExtensionHeader(ElfCase):
    def test_extension_adds_commands_after_the_unchanged_header(self):
        cfg = self.cfg()
        plain, header = cfgmod.render_header(cfg), cfgmod.render_header(cfg, cfgmod.load_extension(EXTENSION, cfg))
        end = "#endif /* DIOLLAMA_NPU_CONFIG_H */\n"
        self.assertTrue(plain.endswith(end) and header.startswith(plain[: -len(end)]) and header.endswith(end))
        for line in (f'#define DIO_NPU_EXTENSION_REVISION "{DESIGN}"', "#define DIO_NPU_CMD_REQUANT 31",
                     "#define DIO_NPU_REQUANT_ROWS_RS 2", "#define DIO_NPU_REQUANT_ROWS_LOW 32",
                     "#define DIO_NPU_REQUANT_ROWS_WIDTH 16", "#define DIO_NPU_CMD_PROBE 38",
                     '    __asm__ volatile(".insn r 0x7b, 3, 31, x0, %0, %1"', 'section(".diollama.isa")',
                     "    char revision[112]; /* NUL padded (128 bytes) */", f"    1, {len(DESIGN)},", f'    "{DESIGN}",'):
            self.assertIn(line, header)
        self.assertEqual(pf.ISA_RECORD.size, 128)

    def test_encoders_round_trip(self):
        cfg = self.cfg()
        fields = cfgmod.load_extension(EXTENSION, cfg)["commands"][0]["fields"]
        rng = random.Random(16)
        cases = [[0] * len(fields), [(1 << f["width"]) - 1 for f in fields], [1 << f["width"] for f in fields]]
        cases += [[rng.getrandbits(f["width"] + 1) for f in fields] for _ in range(300)]
        types = [next(f"uint{n}_t" for n in (8, 16, 32, 64) if f["width"] <= n) for f in fields]
        calls = ["    show(dio_npu_encode_requant(" + ", ".join(f"({t})UINT64_C({v})" for t, v in zip(types, values)) + "));"
                 for values in cases]
        program = "\n".join([
            "#include <stdio.h>", '#include "diollama_npu_config.h"',
            "static void show(struct dio_npu_operands op)", "{",
            '    printf("%llx %llx\\n", (unsigned long long)op.rs1, (unsigned long long)op.rs2);', "}",
            "int main(void)", "{", *calls, "    show(dio_npu_encode_probe());", "    return 0;", "}", ""])
        expected = []
        for values in cases:
            regs = {"rs1": 0, "rs2": 0}
            for f, value in zip(fields, values):
                regs[f["reg"]] |= (value & ((1 << f["width"]) - 1)) << f["low"]
            expected.append(f"{regs['rs1']:x} {regs['rs2']:x}")
        expected.append("0 0")
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "diollama_npu_config.h"), "w", encoding="utf-8") as fh:
                fh.write(cfgmod.render_header(cfg, cfgmod.load_extension(EXTENSION, cfg)))
            with open(os.path.join(tmp, "encode.c"), "w", encoding="utf-8") as fh:
                fh.write(program)
            for compiler, language in ((os.environ.get("HOSTCC", "cc"), "-std=c99"),
                                       (os.environ.get("HOSTCXX", "c++"), "-std=c++11")):
                binary = os.path.join(tmp, "encode")
                flags = [language, "-Wall", "-Wextra", "-Werror", "-pedantic"]
                if language == "-std=c++11":
                    flags += ["-x", "c++"]
                subprocess.run([compiler, *flags, "-o", binary, os.path.join(tmp, "encode.c")], check=True)
                done = subprocess.run([binary], capture_output=True, text=True, check=True)
                self.assertEqual(done.stdout.splitlines(), expected, compiler)

    def test_extension_is_checked(self):
        cfg = self.cfg()
        good = EXTENSION["commands"][0]

        def one(**command):
            return {"revision": DESIGN, "commands": [{**good, **command}]}

        def field(name="a", reg="rs1", low=0, width=8):
            return {"name": name, "reg": reg, "low": low, "width": width}

        for bad in ({**EXTENSION, "revision": "GemminiAisaV1"}, {**EXTENSION, "revision": "PoTALAisaV1@" + "3f" * 32},
                    {**EXTENSION, "commands": []}, {**EXTENSION, "extra": 1}, one(funct7=2), one(funct7=126),
                    one(funct7=128), {**EXTENSION, "commands": [good, {**good, "name": "OTHER"}]}, one(name="re-quant"),
                    one(extra=1), one(fields=[field("int")]), one(fields=[field("uint64_t")]),
                    one(fields=[field("dio_x")]), one(fields=[field(reg="rs3")]), one(fields=[field(low=60)]),
                    one(fields=[field(width=0)]), one(fields=[field(), field("b", low=7, width=2)])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cfgmod.load_extension(bad, cfg)
        collide = {"revision": DESIGN, "commands": [
            {"name": "A", "funct7": 40, "fields": [field("B_C", width=1)]},
            {"name": "A_B", "funct7": 41, "fields": [field("C", width=1)]}]}
        for bad, symbol in ((collide, "DIO_NPU_A_B_C_RS"), (one(name="ISSUE"), "dio_npu_issue")):
            with self.subTest(symbol=symbol), self.assertRaisesRegex(ValueError, f"{symbol} is taken"):
                cfgmod.render_header(cfg, cfgmod.load_extension(bad, cfg))

    def test_cli_renders_an_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, extension, out = (os.path.join(tmp, name) for name in ("config.json", "ext.json", "h.h"))
            with open(config, "w", encoding="utf-8") as fh:
                json.dump({"system": {"gemmini": GEMMINI}}, fh)
            with open(extension, "w", encoding="utf-8") as fh:
                json.dump(EXTENSION, fh)
            self.assertEqual(cfgmod.main(["--config", config, "--extension", extension, "-o", out]), 0)
            with open(out, encoding="utf-8") as fh:
                self.assertIn(f'#define DIO_NPU_EXTENSION_REVISION "{DESIGN}"', fh.read())
            with open(extension, "w", encoding="utf-8") as fh:
                json.dump({**EXTENSION, "revision": "GemminiAisaV1"}, fh)
            with contextlib.redirect_stderr(io.StringIO()) as said:
                self.assertEqual(cfgmod.main(["--config", config, "--extension", extension, "-o", out]), 1)
            self.assertIn("extension revision", said.getvalue())


class IsaPreflight(ElfCase):
    def test_isa_without_profile_is_not_a_legacy_elf(self):
        path = self.elf({".diollama.isa": isa_record(DESIGN)})
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        for device in (None, CLASS_C):
            with self.subTest(device=device), self.assertRaises(pf.PreflightError) as ctx:
                pf.check(path, False, None, device, digest if device else None)
            self.assertEqual(ctx.exception.field, ".diollama.npu")

    def test_base_elf_runs_on_a_verified_class_c_build(self):
        cfg = self.cfg()
        path = self.elf({".diollama.npu": npu_record(cfg) * 2})
        self.assertEqual(pf.read_isa_revision(path), "GemminiAisaV1")
        self.assertEqual(pf.check(path, False, cfg, VERIFIED),
                         {"execution": "compatible", "elfRevision": "GemminiAisaV1", "deviceRevision": DESIGN})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "dim": 16}, VERIFIED)
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual), ("dim", 32, 16))
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, cfg, CLASS_C)
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual),
                         ("isa revision", DESIGN, "GemminiAisaV1"))

    def test_extension_elf_runs_only_on_its_revision(self):
        cfg = self.cfg()
        path = self.elf({".diollama.npu": npu_record(cfg), ".diollama.isa": isa_record(DESIGN) * 3})
        self.assertEqual(pf.read_isa_revision(path), DESIGN)
        self.assertEqual(pf.check(path, False, cfg, CLASS_C),
                         {"execution": "exact", "elfRevision": DESIGN, "deviceRevision": DESIGN})
        other = {**VERIFIED, "revision": "GemminiAisaV1@" + "0" * 64}
        for device in (other, None):
            with self.subTest(device=device), self.assertRaises(pf.PreflightError) as ctx:
                pf.check(path, False, cfg, device)
            self.assertEqual((ctx.exception.field, ctx.exception.actual), ("isa revision", DESIGN))

    def test_malformed_isa_records(self):
        npu, record = npu_record(self.cfg()), isa_record(DESIGN)
        for sections, field in (({".diollama.isa": record}, ".diollama.npu"),
                                ({".diollama.npu": npu, ".diollama.isa": isa_record(DESIGN, 2)}, ".diollama.isa version"),
                                ({".diollama.npu": npu, ".diollama.isa": b"DIONPUX\0" + record[8:]}, ".diollama.isa magic"),
                                ({".diollama.npu": npu, ".diollama.isa": isa_record("PoTALAisaV1@" + "3f" * 32)},
                                 ".diollama.isa revision"),
                                ({".diollama.npu": npu, ".diollama.isa": record[:-1] + b"x"}, ".diollama.isa revision"),
                                ({".diollama.npu": npu, ".diollama.isa": record + isa_record("GemminiAisaV1@" + "0" * 64)},
                                 ".diollama.isa")):
            with self.subTest(field=field), self.assertRaises(pf.PreflightError) as ctx:
                pf.read_isa_revision(self.elf(sections))
            self.assertEqual(ctx.exception.field, field)

    def test_elf_without_npu_records_runs_on_a_design_only_when_matched_to_its_build(self):
        path = self.elf({".diollama": build_record()})
        self.assertIsNone(pf.check(path, True, None))
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, True, None, CLASS_C)
        self.assertEqual(ctx.exception.field, ".diollama.npu")
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        self.assertEqual(pf.check(path, True, None, CLASS_C, digest), {
            "execution": "legacy-compatible", "elfRevision": None, "deviceRevision": DESIGN, "elfSha256": digest})
        self.assertEqual(pf.check(path, True, None, {**CLASS_C, "class": "E"}, digest), {
            "execution": "exact", "elfRevision": DESIGN, "deviceRevision": DESIGN, "elfSha256": digest})
        for isa, granted, field in (({**CLASS_C, "class": "B"}, digest, "legacy-compatible class"),
                                    ({**CLASS_C, "class": "E"}, "0" * 64, "legacy-compatible sha256"),
                                    (CLASS_C, "0" * 64, "legacy-compatible sha256")):
            with self.subTest(field=field), self.assertRaises(pf.PreflightError) as ctx:
                pf.check(path, True, None, isa, granted)
            self.assertEqual(ctx.exception.field, field)

    def test_isa_records_are_checked(self):
        self.assertEqual(cfgmod.isa_record(VERIFIED), VERIFIED)
        for bad in ({**CLASS_C, "class": "D"}, {**VERIFIED, "class": "E"}, {**CLASS_C, "compatibleWith": "GemminiAisaV1"}, {**CLASS_C, "revision": ""},
                    {key: value for key, value in CLASS_C.items() if key != "base"}, {**CLASS_C, "extra": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cfgmod.isa_record(bad)

    def test_cli_records_the_execution_in_accelerator_json(self):
        path = self.elf({".diollama.npu": npu_record(self.cfg())})
        with tempfile.TemporaryDirectory() as tmp:
            record, run_file = os.path.join(tmp, "isa.json"), os.path.join(tmp, "accelerator.json")
            for name, value in ((record, VERIFIED), (run_file, {"engineSource": {"kind": "bundled"}})):
                with open(name, "w", encoding="utf-8") as fh:
                    json.dump(value, fh)
            self.assertEqual(pf.main([path, "--isa-record", record, "--accelerator-json", run_file]), 0)
            with open(run_file, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), {"engineSource": {"kind": "bundled"}, "isa": {
                    "execution": "compatible", "elfRevision": "GemminiAisaV1", "deviceRevision": DESIGN}})
            with open(record, "w", encoding="utf-8") as fh:
                json.dump(CLASS_C, fh)
            os.unlink(run_file)
            with contextlib.redirect_stderr(io.StringIO()) as said:
                self.assertEqual(pf.main([path, "--isa-record", record, "--accelerator-json", run_file]), 1)
            self.assertIn(f"isa revision: expected {DESIGN}, actual GemminiAisaV1", said.getvalue())
            self.assertFalse(os.path.exists(run_file))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pf.main([path, "--legacy-sha256", "0" * 64])


if __name__ == "__main__":
    unittest.main()
