# Research Papers Corpus

Place reference papers, Ascend architecture notes, operator optimization write-ups, and benchmark notes in this folder (`.pdf`, `.md`, or `.txt`).

The local zero-infrastructure BM25 RAG module (`src/lib/rag.py`) indexes every document under `papers/` and serves compact top-K excerpts to the Node 7 (`ResearchChunk`) agent so small models stay well within their context budget.

To rebuild and query the index manually:

```bash
python -m lib.rag index --papers-dir papers
python -m lib.rag query "Unified Buffer double buffering MTE2" --papers-dir papers --top-k 5
```

## Downloaded Corpus (47 Papers)

### 1. Attention, FlashAttention, MLA & Sparse Attention on Ascend NPUs
| File | Source | Focus |
|---|---|---|
| `2410.16663_FastAttention_FlashAttention2_NPUs.md` | arXiv:2410.16663 | Two-level tiling, tiling-mask, tiling-AllReduce for FlashAttention-2 on Ascend NPUs |
| `2505.14022_xMSDA_Multi_Scale_Deformable_Attention_NPU.md` | arXiv:2505.14022 | Multi-scale deformable attention random-access & UB/MTE optimization on NPU |
| `2509.25224_AMLA_MUL_by_ADD_FlashAttention_Rescaling.md` | arXiv:2509.25224 | MLA decode kernel on Ascend: MUL-by-ADD FP32/INT32 rescaling, Preload Pipeline, hierarchical tiling |
| `2607.04302_HiFA4_4bit_FlashAttention_Ascend_HIF4.md` | arXiv:2607.04302 | 4-bit HiF4 Cube GEMM FlashAttention (`QK^T` & `PV`) with FP16 online softmax on Ascend |
| `2609.32114_HA-NPU_Empowering_Hybrid_Attention_Models_on_NPUs.md` | arXiv:2609.32114 | Linear + standard hybrid attention dataflow, head partitioning & layout planning on NPUs |
| `2609.37538_AVSG_Accelerated_Vectorized_Sparse_Gather.md` | arXiv:2609.37538 | Vectorized sparse gather operator for KV cache offload in sparse-attention serving on CANN |
| `2610.11134_QUILT_Sparse_Attention_Prefill_Shared_Query.md` | arXiv:2610.11134 | Shared-query sparse-attention prefill (SCSD, cascaded sharing) on Ascend NPUs |
| `2611.01940_ReWY_Faster_Backprop_Delta_Rule_Attention.md` | arXiv:2611.01940 | Algebraic backward reduction (7→3 MatMuls) for delta-rule linear attention (incl. Ascend 950DT) |
| `2612.09934_MiniMax-H3_on_Ascend_NPUs_Optimization.md` | arXiv:2612.09934 | Cube-friendly grouped tiling for Video Sparse Attention & pipelines on Ascend NPUs |

### 2. GEMM, MatMul, Mixed-Precision & Dequantization on Ascend NPUs
| File | Source | Focus |
|---|---|---|
| `2507.23387_SGEMM-cube_FP32_GEMM_FP16_Cube_Ascend.md` | arXiv:2507.23387 | Precision-recovery FP32 GEMM approximation via FP16 Cube units on Ascend NPUs |
| `2601.16536_W4A16_Mixed_Precision_MatMul_Ascend_NPUs.md` | arXiv:2601.16536 | W4A16 MatMul on decoupled Cube/Vector architecture: AIV dequant, AIC GEMM, Split-K |
| `2604.08826_HiFloat4_Format_LLM_Pretraining_Ascend_NPUs.md` | arXiv:2604.08826 | HiFloat4 (HiF4) microscaled 4-bit GEMM format & kernels on Ascend NPUs |
| `2605.13915_Multi_Scale_Dequant_Eliminating_Dequant_Bottleneck.md` | arXiv:2605.13915 | Activation decomposition to eliminate Cube/Vector dequantization bottleneck on Ascend |
| `2608.10803_AdaptCore_Adaptive_MatMul_Dynamic_Shapes_Ascend.md` | arXiv:2608.10803 | Hardware-aware 2D tiling taxonomy & analytical cost model for dynamic-shape MatMul on Ascend |
| `2609.16009_Vectorization_Narrow_Matrix_Multiplication_Ascend.md` | arXiv:2609.16009 | Offloading narrow MatMul / GEMV to Vector (AIV) units in AscendC to balance AIC/AIV |
| `MDPI2026_HGEMM_Low_Precision_GEMM_Ascend_NPU.md` | DOI:10.3390/computers15010039 | HGEMM dual-stream pipeline scheduling, Split-K/ShuffleK, tiling & memory optimization on Ascend |
| `MDPI2026_CGEMM_Complex_GEMM_Ascend_NPU.md` | DOI:10.3390/computers15070407 | Complex GEMM (4M scheme) with AIC/AIV dual-stream pipeline & fine-grained Cube scheduling |

### 3. Sparse Matrix Multiplication (SpMM) & GNNs on Ascend NPUs
| File | Source | Focus |
|---|---|---|
| `2606.22482_NeutronSparse_Heterogeneous_Engines_SpMM_NPUs.md` | arXiv:2606.22482 | Coordinating heterogeneous Cube/Vector engines for SpMM on NPUs |
| `2611.01936_Ascend-SpMM_Accelerating_SpMM_on_Ascend_NPUs.md` | arXiv:2611.01936 | Memory-centric cost model, dense→Cube / sparse→Vector mapping, ring-buffer implicit sync |
| `2611.11823_AscSpMM_Pipelined_Vector_Cube_Collaboration.md` | arXiv:2611.11823 | Pipelined Vector-Cube collaboration and software-managed buffer tiling for SpMM on Ascend |
| `2606.01161_AcOrch_GNN_Training_CPU_NPU_Heterogeneous.md` | arXiv:2606.01161 | Two-level pipelined AIC/AIV/CPU task orchestration for GNN training on Ascend 910B |

### 4. Non-GEMM Primitives, MoE, Pipelines, Verification & Architecture Characterization
| File | Source | Focus |
|---|---|---|
| `2505.15112_Parallel_Scan_on_Ascend_AI_Accelerators.md` | arXiv:2505.15112 | Cube-accelerated parallel prefix sum (scan), radix sort, masking & Top-K/Top-P in AscendC |
| `2506.23906_Segmented_Operations_Using_Matrix_Multiplications.md` | arXiv:2506.23906 | MMV-RAM model & Cube-based segmented scan/sum primitives on Ascend 910B |
| `2506.12708_CloudMatrix384_Serving_LLMs_Huawei.md` | arXiv:2506.12708 | CloudMatrix384 / Ascend 910C specialized operators (FusedMLA, UB-based EP dispatch, INT8) |
| `2604.09742_Efficient_Matrix_Implementation_RoPE.md` | arXiv:2604.09742 | Reformulating Rotary Position Embedding (RoPE) from Vector split/merge to Cube matrix ops |
| `2605.07881_AccelSync_Verifying_Synchronization_Accelerator_Pipelines.md` | arXiv:2605.07881 | Static verification of DMA/MTE/Vector/Cube/Scalar sync primitives in CANN pipeline programs |
| `2605.23764_HyperParallel-MoE_Multi_Core_Interleaved_Scheduling.md` | arXiv:2605.23764 | Single-kernel multi-core interleaved AIC/AIV scheduling & AIV one-sided comm for MoE on Ascend |
| `2607.20120_Ascend_to_Science_AI_Chips_Scientific_Computing.md` | arXiv:2607.20120 | Kernel-centric characterization of Ascend 910A/910B/910C memory hierarchy, Cube & Vector units |
| `2611.22844_Graph_Superoptimization_Transfer_Triton_Ascend_910B3.md` | arXiv:2611.22844 | Adapting Mirage tensor-graph superoptimizer to Triton on Ascend 910B3 |
| `2611.29301_AscendFHE_Fully_Homomorphic_Encryption_Ascend.md` | arXiv:2611.29301 | CKKS polynomial arithmetic, local buffer management & vector pipelines on Ascend NPUs |
| `2611.29353_NPUFHE_CKKS_Execution_System_Ascend_NPUs.md` | arXiv:2611.29353 | CKKS NTT/polynomial tiling & Vector/Cube scheduling on Ascend NPUs |

### 5. Automated AscendC Kernel Optimization, Compilation, Agents & Benchmarks
| File | Source | Focus |
|---|---|---|
| `2512.23424_AKG_Kernel_Agent_Cross_Platform_Kernel_Synthesis.md` | arXiv:2512.23424 | Multi-agent polyhedral & cross-platform kernel synthesis (AKG / CANN / Triton / TileLang) |
| `2601.07160_AscendKernelGen_LLM_Kernel_Generation_NPU.md` | arXiv:2601.07160 | Systematic study of LLM-based Ascend kernel generation, Ascend-CoT & NPUKernelBench |
| `2601.22760_AscendCraft_DSL_Guided_Transcompilation.md` | arXiv:2601.22760 | DSL-guided lowering passes into AscendC kernels across MTE, Cube & Vector units |
| `2603.23566_AscendOptimizer_Episodic_Agent_Operator_Optimization.md` | arXiv:2603.23566 | Coupled host-side tiling evolutionary search + optimization-rewind kernel motifs for AscendC |
| `2605.28213_KLineage_Kernel_Optimization_Deoptimizing_Experts.md` | arXiv:2605.28213 | Validation-gated deoptimization to mine kernel optimization preconditions (incl. Ascend) |
| `2607.20518_CANN_Bench_Benchmarking_Agent_Kernels_NPU.md` | arXiv:2607.20518 | Hardware-anchored CANN Bench evaluating Ascend kernels vs. roofline & algorithmic limits |
| `2607.23089_Compiler_Grounded_Diagnosis_Triton_Ascend_Kernels.md` | arXiv:2607.23089 | Cross-layer profiling + IR compiler-grounded diagnosis for Triton kernels on Ascend 950 |
| `2607.26661_AgenticCANN_Automated_AscendC_Operator_Generation.md` | arXiv:2607.26661 | Knowledge-augmented agentic evolution for Ascend C operators on Ascend 910B |
| `2610.23950_ATRL_Compaction_Aware_RL_Ascend_Triton.md` | arXiv:2610.23950 | Compaction-aware RL & Ascend knowledge base for long-horizon Ascend Triton kernel optimization |
| `2610.27588_Beyond_Experience_Knowledge_Guided_NPU_Kernel_Gen.md` | arXiv:2610.27588 | Hardware-knowledge-guided evolution for Ascend C operator generation & optimization |
| `2610.29171_TrainBridge_Agentic_NPU_Training_Optimization.md` | arXiv:2610.29171 | GPU-compilation-evidence-guided operator fusion & training optimization on Ascend NPUs |
| `2610.31034_CANNBot-CAKE_Collaborative_Agentic_Kernel_Evolution.md` | arXiv:2610.31034 | CANN-native multi-DSL routing, UB double buffering & CAKE Book knowledge reuse |
| `2611.04998_ForgeKernel_Self_Evolving_Kernels_Ascend_GPU.md` | arXiv:2611.04998 | Hardware-mechanism distillation & architectural kernel evolution (#1 on CANN-Bench 910C/950) |
| `2611.17621_AscendGYM_Cost_Aware_Kernel_Opt_Benchmark.md` | arXiv:2611.17621 | 48 real-world Ascend NPU training/inference kernels & cost-aware optimization benchmark |
| `2612.04382_CANN_Bench_2_Hardware_Anchored_Kernel_Benchmark.md` | arXiv:2612.04382 | CANN Bench 2 frontier Ascend NPU kernel benchmark & failure/bottleneck analysis |
| `2612.09625_AscendLLM_Agentic_Post_Training_Ascend_Kernels.md` | arXiv:2612.09625 | Experience-driven post-training for Ascend C tiling, data movement & pipeline sync |
