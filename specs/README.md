# RDNA 2 (`gfx103x`) & RDNA 3 (`gfx110x`) Official Architecture & ISA Specifications

These vendor reference documents live locally under `hix2/specs/` (raw multi-MB files are git-ignored via `.gitignore`; re-download with the exact URLs below).

| File | Description | SHA-256 | Source URL |
|---|---|---|---|
| `rdna2-shader-instruction-set-architecture.pdf` | AMD RDNA 2 Instruction Set Architecture Reference Guide (official PDF, ~4.4 MB) | `22aec03f2706dba2e148ffde1f3a25d5cdd42c71a96f95240aeb48d995d44795` | `https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf` |
| `rdna3-shader-instruction-set-architecture-feb-2023.pdf` | AMD RDNA 3 Instruction Set Architecture Reference Guide (official PDF, ~3.2 MB) | `d87bdd09e85839e86c1374b5485f76c57cbb81a3bfbd4eb8a5ab197509151a72` | `https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf` |
| `amdgpu_isa_rdna2.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 2`, `ArchitectureId=6`, Schema `1.1.1`, Release `2026-02-20`, ~11.2 MB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `d671ecbc36543674ab59e9b2feffd56718fd2137e7ad913c314f2e2508b9f4f7` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `amdgpu_isa_rdna3.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 3`, `ArchitectureId=8`, Schema `1.1.1`, Release `2026-02-20`, ~12.1 MB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `6eee5f8737172adf08c0e7d5994ea916e9555b9c23ccb9ec80d9ee38678733b4` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `AMDGPUUsage.html` | LLVM AMDGPU Backend Reference (COV6 `.kd` descriptors, `NT_AMDGPU_METADATA`, kernargs, ELF ABI) | `c678a4830f86a76a3211910a5ab9671f9b61f194b5510b770351d9a7a08edd36` | `https://llvm.org/docs/AMDGPUUsage.html` |

## Querying & Regenerating ISA Quick References

```bash
# Search instructions by regex (RDNA 2 or RDNA 3)
python3 tools/query_isa.py --arch rdna2 --search 'V_DOT|V_PERM'
python3 tools/query_isa.py --arch rdna3 --search 'WMMA|BF16|DOT'

# Inspect full encoding, bitfields, and operands for one instruction
python3 tools/query_isa.py --arch rdna2 --insn V_DOT4_I32_I8
python3 tools/query_isa.py --arch rdna3 --insn V_WMMA_F32_16X16X16_BF16

# Regenerate quick references from the machine-readable XMLs
python3 tools/query_isa.py --arch rdna2 --emit-quickref docs/RDNA2_ISA_QUICKREF.md
python3 tools/query_isa.py --arch rdna3 --emit-quickref docs/RDNA3_ISA_QUICKREF.md
```
