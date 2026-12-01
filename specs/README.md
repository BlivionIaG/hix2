# RDNA 2 (`gfx1030`) Official Architecture & ISA Specifications

These vendor reference documents live locally under `hix2/specs/` (raw multi-MB files are git-ignored via `.gitignore`; re-download with the exact URLs below).

| File | Description | SHA-256 | Source URL |
|---|---|---|---|
| `rdna2-shader-instruction-set-architecture.pdf` | AMD RDNA 2 Instruction Set Architecture Reference Guide (official PDF, ~4.4 MB) | `22aec03f2706dba2e148ffde1f3a25d5cdd42c71a96f95240aeb48d995d44795` | `https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf` |
| `amdgpu_isa_rdna2.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 2`, `ArchitectureId=6`, Schema `1.1.1`, Release `2026-02-20`, ~11.2 MB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `d671ecbc36543674ab59e9b2feffd56718fd2137e7ad913c314f2e2508b9f4f7` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `AMDGPUUsage.html` | LLVM AMDGPU Backend Reference (COV6 `.kd` descriptors, `NT_AMDGPU_METADATA`, kernargs, ELF ABI) | `c678a4830f86a76a3211910a5ab9671f9b61f194b5510b770351d9a7a08edd36` | `https://llvm.org/docs/AMDGPUUsage.html` |

## Querying & Regenerating ISA Quick Reference

```bash
# Search instructions by regex
python3 tools/query_isa.py --search 'V_DOT|V_PERM'

# Inspect full encoding, bitfields, and operands for one instruction
python3 tools/query_isa.py --insn V_DOT4_I32_I8

# Regenerate docs/RDNA2_ISA_QUICKREF.md from amdgpu_isa_rdna2.xml
python3 tools/query_isa.py --emit-quickref docs/RDNA2_ISA_QUICKREF.md
```
