# Efficient Low-Precision GEMM on Ascend NPU: HGEMM's Synergy of Pipeline Scheduling, Tiling, and Memory Optimization

- **Source**: DOI:10.3390/computers15010039 (MDPI Computers, Vol. 15, Issue 1, 2026)
- **Published**: 2026-01
- **Authors**: Erkun Zhang, Pengxiang Xu, Lu Lu

---
Article

Efficient Low-Precision GEMM on Ascend NPU: HGEMM's Synergy of Pipeline Scheduling, Tiling, and Memory Optimization Erkun Zhang 1,2, * , Pengxiang Xu 2

*

and Lu Lu 2,3, *

School of Future Technology, South China University of Technology, Guangzhou 510641, China Pengcheng Laboratory, Shenzhen 518071, China School of Computer Science & Engineering, South China University of Technology, Guangzhou 510006, China Correspondence: ftcallmezk@mail.scut.edu.cn (E.Z.); lul@scut.edu.cn (L.L.)

## Abstract

As one of the most widely used high-performance kernels, General Matrix Multiplication, or GEMM, plays a pivotal role in diverse application fields. With the growing prevalence of training for Convolutional Neural Networks (CNNs) and Large Language Models (LLMs), the design and implementation of high-efficiency, low-precision GEMM on modern Neural Processing Unit (NPU) platforms are of great significance. In this work, HGEMM for Ascend NPU is presented, which enables collaborative processing of different computation types by Cube units and Vector units. The major contributions of this work are the following: (i) dual-stream pipeline scheduling is implemented, which synchronizes padding operations, matrix-matrix multiplications, and element-wise instructions across hierarchical buffers and compute units; (ii) a suite of tiling strategies and a corresponding strategy selection mechanism are developed, comprehensively accounting for the impacts from M, N, and K directions; and (iii) SplitK as well as ShuffleK methods are raised to address the challenges of memory access efficiency and AI Core utilization. Extensive evaluations demonstrate that our proposed HGEMM achieves an average 3.56× speedup over the CATLASS template-based implementation under identical Ascend NPU configurations, and an average 2.10× speedup relative to the cuBLAS implementation on Nvidia A800 GPUs under general random workloads. It also achieves a maximum computational utilization exceeding 90% under benchmark workloads. Moreover, the proposed HGEMM not only significantly outperforms the CATLASS template-based implementation but also delivers efficiency comparable to the cuBLAS implementation in OPT-based bandwidth-limited LLM inference workloads. Keywords: GEMM; ascend NPU; LLM inference; pipeline scheduling

Academic Editor: Paolo Bellavista Received: 22 November 2025 Revised: 31 December 2025 Accepted: 7 January 2026 Published: 8 January 2026 Copyright: © 2026 by the authors. Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license.

Computers 2026, 15, 39

## 1. Introduction

General Matrix Multiplication, or GEMM, is one of the most widely used highperformance kernels and applied in a variety of engineering fields [1-3]. Recent years have observed that AI is drawing more and more popularity, and GEMM also acts a keystone in many AI applications. Some typical applications are Convolution Neural Networks (CNNs) and Large-scale Language Models (LLMs) in Natural Language Processing (NLP) tasks. With increasing popularity of research and application on a variety of AI tasks, a series of Basic Linear Algebra Subprograms (BLAS) libraries (e.g., cuBLAS [4], rocBLAS [5], BLIS [6], and MAGMA [7]) and corresponding kernel-level templates (e.g., CUTLASS [8,9]

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

2 of 20

and CATLASS [10,11]) have been developed that ease the use of the hardware design and its ability in computations. There has already been a variety of studies focusing on the utilization of half-precision GEMM (HGEMM) for CNNs and LLMs [12,13], where matrices are relatively small and difficult to utilize hardware ability without dedicated optimization strategies. An example is the Llama-2-7B model [14], where the matrix size is 2048, 128, and 2048 along M, N, and K directions, respectively, for the matrix multiplication of Query (Q) and Key (K) in self-attention calculation through the implementation of GEMM. In addition, to further accelerate trainings on LLMs as well as enhance memory savings, there are efforts of applying lower-precision GEMMs including INT8 [15], FP6, [16] and INT4 precisions [17,18]. A prevalent strategy involves coalescing multiple lightweight operations into a single, computationally intensive kernel -- a design choice that has driven the widespread adoption of batched GEMM. Indeed, extensive empirical evidence has validated that batched GEMM yields substantial performance gains for workloads dominated by small-matrix multiplications [19-21]. Such operations are ubiquitous across domains including tensor computation, deep learning, and finite element analysis [22,23]. The architecture of Graphics Processing Unit (GPU) determines that it is skilled for parallel processing and graphic rendering, and is nowadays commonly used to accelerate AI tasks where high-density computational loads are involved [19,24,25]. On the other hand, Neural Processing Unit (NPU) can be considered to be a simplified GPU, which preserves the Stream Multiprocessor (SM) while it removes rendering unit. Although NPU is designed to accelerate deep learning algorithms initially, it still delivers significantly higher performance for a wide variety of AI tasks compared to CPU and even GPU in certain scenarios today, and greatly improves cost-energy performance [26-28]. With decreased power consumption and simplified structure leading to a shrink in dimension, NPU has already been applied to portable devices such as smart phones to cope with the increasing demand on mobile Deep Neural Network (DNN) applications [28,29]. It is worth pointing out that when it comes to Ascend NPU, HGEMM is the base of quantized lower-precision GEMMs since FP16 precision is the lowest precision supported by the Cube unit embedded in hardware architecture. Moreover, the separated layout of Cube and Vector units brings excessive memory movements across the NPU's hierarchical memory and disrupts computation pipelines unless there are well-orchestrated overlaps, due to the fact that element-wise operations (e.g., quantization and dequantization) can only be conducted on a Vector unit, while a Cube unit provides high computational ability that handles high-efficiency matrix-matrix multiplications. To address these challenges, we design and optimize HGEMM on Ascend NPU, which makes use of both Cube and Vector units to handle matrix-matrix multiplication and element-wise accumulation, respectively. By leveraging the Single-Program-Multiple-Data (SPMD) structure and dual-stream AIC/AIV pipelines (Ascend Instruction Cube/Vector streams, for parallel Cube and Vector operations) of Ascend NPU, our proposed HGEMM strikes high computational efficiency and minimizes excessive latency from memory access. To sum up, the main contributions of this study are as follows: •

•

AIC/AIV Dual-Stream Pipeline Scheduling. Both AIC and AIV streams are deployed, with elaborately orchestrated pipelining adopted to achieve high-efficiency HGEMM, which synchronizes padding operations, matrix-matrix multiplications, and elementwise instructions across hierarchical buffers and compute units. Self-Adaptive Tiling Design. A suite of tiling strategies along with a corresponding strategy selection mechanism is proposed to determine the optimal tiling strategy for each specific matrix size. This mechanism balances the reduction in accumulation loops in the K direction and the maximization of hardware utilization in the M and

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

3 of 20

•

N directions. Such an approach is also applicable to other SPMD-based GPU, NPU, or TPU architectures aiming to exploit hardware capabilities. Memory Access and Hardware Occupancy Utilization. The ShuffleK and SplitK methods are proposed to address the challenges of memory access efficiency and AI Core occupancy, respectively. The ShuffleK method alleviates the occurrence of serial access to shared and global memory, while the SplitK method resolves insufficient workload in small matrix scenarios, thereby improving HGEMM efficiency across a broad range of workloads.

The rest of the paper is organized as follows. Section 2 demonstrates the motivation of this research and related works. Section 3 introduces a GEMM routine as well as Ascend NPU architecture. Section 4 describes the execution of our proposed HGEMM algorithm, tiling design and pipelining optimizations in Ascend NPU environment in detail. Section 5 evaluates the effect of our proposed optimized HGEMM under a series of AI task workloads as well as benchmark workloads. Section 6 concludes the paper.

## 2. Motivation and Related Works

## 2.1. Motivation

Despite the variety of studies on low-bit matrix multiplications for efficient LLM inference [30-32], GPUs with Single-Instruction-Multiple-Thread (SIMT) instruction sets are the common hardware implementations in the research. Meanwhile, there is relatively less focus on low-precision GEMM based on NPUs with Single-Program-Multiple-Data (SPMD) instruction sets. More specifically, when it comes to Ascend NPU, HGEMM is the base of quantized lower-precision GEMMs due to hardware restrictions. In other words, weights stored in files in low precisions must be converted to FP16 precision before calling the GEMM operator on Ascend NPU. As a result, it is of great significance to utilize HGEMM on Ascend NPU with consideration of hardware characteristics, empowering HGEMM as well as quantized lower-precision GEMMs and further accelerated trainings on LLMs. The Ascend NPU employs a separated layout design of Cube units and Vector units, which contrasts with the thread-centric execution of GPUs, presenting challenges in utilizing HGEMM that different optimization strategies for parallelism and instruction flow must be designed with. Although it is ideal to perform all HGEMM calculations in Cube units so as to fully exploit computability of Ascend NPU, necessary element-wise instructions can only be executed by Vector units, which is determined by hardware design, resulting in ineludible off-chip memory access and further affecting computation efficiency. Compounding this issue, prior work has shown that for most Machine Learning (ML) inference services, a single workload with varying input batch sizes can utilize less than half of the total available computational capacity, owing to the unbalanced occupancy of different compute units [33]. Thus, it is critical to design a streamlined instruction flow and corresponding optimization strategies to balance workload distribution between Cube units and Vector units, thereby enhancing overall computational efficiency.

## 2.2. Related Works

It is evident that the efficacy of GEMM optimization is heavily contingent on tiling strategies. Tiling essentially enhances memory access locality by partitioning matrix dimensions into smaller tiles that can be accommodated within different levels of the memory hierarchy. This, in turn, reduces the volume of high-overhead data transfers between global memory and computing units while boosting arithmetic intensity [34,35]. Hierarchical tiling designs, which are tailored to the concurrency levels of thread blocks, warps, and tensor cores, have emerged as a mainstream approach for GPU-based GEMM optimization. The HyTiS framework proposed by Zhang et al. [36] enables efficient GPU GEMM exe-

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

4 of 20

cution by integrating multi-level tiling with optimized wave scheduling, thus achieving substantial improvements in hardware resource utilization. Notably, this optimization methodology can be extended to the Ascend NPU architecture, provided that the Ascend platform is equipped with a hierarchical buffer design that is compatible with the core principles of multi-level tiling. Li et al. [24] present a coordinated tiling and batching framework that is applicable to both fixed-size and variable-size batched GEMM operations. The primary contribution of this work lies in its methodology for the quantized analysis of parallelism, which is realized by introducing a thread-level parallelism (TLP) model and a single-thread performance model. However, only effect on performance from BX and BY are explored while BK remains constant while seeking the best tiling strategy in this research since thread-centric GPU is the main focus on hardware environment. It is possible that reducing accumulation along the K direction may be of equal effectiveness on performance enhancement compared with increasing parallelism on Ascend NPU. Apart from enhancing parallelism via advanced tiling designs, minimizing memory access-induced latency is equally critical. There are efforts from Ernst et al. [25], Rivera et al. [37], and Tang et al. [38] that focus on enhancement of memory access efficiency and cache hit rate. Park et al. [39] present LUT-GEMM that realizes quantized 4-bit precision matrix multiplication through a lookup table (LUT)-based computation technique, eliminating the resource-intensive dequantization process and reducing computational costs for weight-only quantization. NeuPIMs, a heterogeneous acceleration system raised by Heo et al. [40], jointly exploits GEMM-focused NPU and GEMV-optimized PIM devices, increasing efficiency in both compute-intensive GEMM and bandwidth-heavy GEMV operations throughout training of LLMs. In addition, there may exist multiple modes of memory access for certain hardware structure that behaves differently for varying data transfer efficiency for different granularity [22]. Optimizations targeting memory access efficiency play a pivotal role in boosting computational performance for tall-and-skinny matrices and batched small matrices, both of which are ubiquitous in LLM training workflows. Furthermore, pipelining optimization -- which overlaps data movement and computation stages to eliminate idle cycles -- has emerged as a core research direction for enhancing GEMM efficiency, with extensive explorations conducted across heterogeneous hardware platforms. LiquidGEMM [41] presents an implicit fine-grained pipelining mechanism that enables full overlap of weight loading, dequantization, and matrix multiply-accumulate (MMA) operations among warp groups without software synchronization. This mechanism significantly hides the overhead of dequantization and improves hardware utilization. Another notable advancement is Stream-K++ [42], an enhanced scheduling algorithm for GPU GEMM that expands scheduling policies and integrates Bloom filters to rapidly eliminate unsuitable configurations. By optimizing pipeline workload balancing, it achieves substantial performance gains in specific scenarios. Regarding NPU architectures, pipelining optimization emphasizes adaptation to the characteristics of multi-core collaboration and heterogeneous integration. Taking the Ryzen AI NPU series as an example, systematic optimization methodologies spanning the XDNA and XDNA2 architectures enhance the pipelining of data transmission and computation by leveraging hardware-native features, thereby achieving state-of-the-art throughput for GEMM workloads in both INT8 and BF16 precision GEMM workloads [43].

## 3. Backgrounds

## 3.1. GEMM Routine

An M × N × K GEMM performs a combined multiplication and accumulation on matrix: C = αAB + βC, which involves two scalars: α and β, and three dense matrices: A( M×K ) , B(K × N ) , and C( M× N ) , with 2MNK arithmetic operations in total. As presented

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

5 of 20

in Figure 1, when performing a GEMM, both matrices A and B will be first tiled into several panels. We specify blockC( M0 ×K0 ) as a single block in C, which is obtained from multiplication of panel A( M0 ×K ) and panelB(K × N0 ) . Usually, the K dimension is so large that both panel A and panelB are further clipped along the K direction into several blocks so as to fit in on-chip buffers, and the result of blockC becomes the following: blockC =

∑ panel Ai × panelBi

(1)

i

where panel Ai stands for the i-th block in panel A, with a similar definition for panelB. Calculation of different blockC can be assigned to different cores and executed simultaneously. N

Core (0,0)

Core (1,0)

Core (N,0)

… 0 B K

M0

K0

Core (0,M)

…

C

…

Core (N,1)

…

…

A

Core (1,1)

K

M

Core (0,1)

Core (1,M)

Core (N,M)

…

N0

Figure 1. GEMM routine and its relationship with hardware structure.

## 3.2. Ascend NPU Architecture

The Ascend NPU is typically designed for versatile AI computations with outstanding power efficiency [29]. Unlike SIMT-based GPUs, SPMD instruction set is applied to Ascend NPU [44], where kernel function is launched to all AI Cores and execute simultaneously unless there is a defined synchronization instruction. Figure 2 shows the layout of Ascend NPU: each NPU consists of multiple AI Cores and they are connected with shared global memory (GM). Each AI Core contains one Cube unit, two Vector units and special function units. Specifically, the Cube unit is tailored for dense matrix-matrix multiplication operations. It accomplishes a 16 × 16 × 16 matrix-matrix multiplication within a single clock cycle, corresponding to a total of 4096 arithmetic operations. The Vector unit, analogous to the thread unit in a GPU, processes 256-bit (i.e., 32-byte) element-wise operations per clock cycle. To enable parallel execution of Cube and Vector operations, dual-stream AIC/AIV pipelines are integrated into the design. In addition, the address of GM in the Ascend NPU adheres to a 512-byte alignment requirement, which is inherently dictated by its hardware design. Specifically, when the GM address satisfies this 512-byte alignment condition, data transfer efficiency is significantly enhanced. This alignment constraint, in turn, exerts a direct impact on both the design of the tiling strategy and the performance evaluation presented in subsequent sections. The Memory Transfer Engine (MTE) manages the reading and writing of internal data between buffers at different levels, with a minimum granularity of 32 bytes. These buffers include the on-chip L1 buffer, the on-chip L0 buffer within the Cube unit, and the on-chip unified buffer (UB) associated with the Vector unit. As illustrated in Figure 3, the MTE comprises three operating modes, namely MTE1, MTE2, and MTE3. All MTE instructions

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

6 of 20

support programmable asynchronous data transfers, enabling parallel execution with the computational units. USB PCIe NIC

Ascend NPU

Ctrl CPU

TS

AI CPU

Vector Unit

AI Core

BUS

DVPP

Vector Unit

Global Memory (GM)

GPIO

Cube Unit

DDR/HBM

Figure 2. Architecture of Ascend NPUs [45]. AIC L0A L1 L0B

GM

Cube Instruction

L0C

L2 UB

Vector Instruction

AIV MTE1 Instruction

MTE2 Instruction

MTE3 Instruction

Figure 3. Dataflow within the AI Core under distinct MTE modes [46]. MTE instructions operating under different working modes support asynchronous execution.

## 4. Designing and Optimizing HGEMM on Ascend NPU

## 4.1. HGEMM at a Glance

Considering the aforementioned challenges and architectural characteristics, we propose a high-performance HGEMM implementation tailored for the Ascend NPU. This implementation coordinates Cube units and Vector units to achieve near-peak performance, comprising three core stages: preparation, matrix-matrix multiplication, and element-wise accumulation. To hide memory access latency, a double buffering strategy is deployed on the on-chip L0 buffers and UBs. Consequently, the maximum capacity of the L0 buffers for both input and output matrices is limited to (256 × 128), or 32,768 elements in FP32 precision, which imposes constraints on the tiling design. Details of tiling design are further elaborated in Section 4.2. The design of our proposed GEMM is presented in Algorithm 1. Specifically, AIC and AIV instructions are dispatched to all AI Cores synchronously, with synchronization instructions integrated to regulate inter-core coordination. To elaborate on the detailed design of our proposed HGEMM, we follow a sequential workflow as described below. First, we retrieve the global memory (GM) addresses of matrices A, B, and C, and load these matrices into the unified buffer (UB). Second, we perform padding on matrices A and B, and store the padded versions to specified GM addresses, while matrix C remains resident in the UB. Padding is well documented to significantly improve memory access efficiency [13,22] and is widely adopted in GEMM optimization [47,48]. In our algorithm, padding ensures that data adheres to the 512-byte

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

7 of 20

alignment requirement, thereby enhancing memory contiguity and boosting data transfer efficiency. Third, corresponding panels of matrices A and B are loaded into the L1 buffer, while single blocks of the panel A and panelB are further loaded into the L0A and L0B buffers, respectively. Starting from line 29, the Cube unit is responsible for executing the matrix-matrix multiplication operation C1 = AB, with C1 stored in L0C buffer in FP32 precision due to hardware architecture and numerical stability requirements, and quantized to FP16 precision upon being written back to GM. This step leverages the high-density computing capability of Cube unit, which facilitates the overall parallelism of the system. Fourth, beginning from line 14, the Vector unit performs the element-wise matrix-scalar multiplication C2 = βC. Concurrently, matrix C1 is loaded into the UB, and another element-wise matrix-scalar multiplication C3 = αC1 is executed via a Vector unit starting from line 17. Finally, the Vector unit handles the element-wise accumulation operation C = C2 + C3 , yielding a result that is fully consistent with the standard GEMM definition: C = αAB + βC. Algorithm 1 Code skeleton of HGEMM execution design on Ascend NPU Input: Matrix A, B, and C in FP16 precision, Scalar α and β in FP16 precision. Output: C = αAB + βC in FP16 precision. CPU Instructions: 1: panelnumA = ⌈ M/M0 ⌉, panelnumB = ⌈ N/N0 ⌉, panel2blocknum = ⌈K/K0 ⌉, blocknumC = ⌈ M/M0 ⌉ ∗ ⌈ N/N0 ⌉ AIV Instructions: 2: Reset all sync 3: UB_al pha ← MTE2( GM_al pha ) //Load α and β from GM to UB 4: UB_beta ← MTE2( GM_beta ) 5: for i = 0 to panelnumA do 6: Padding on panel A[i ] 7: end for 8: for i = 0 to panelnumB do 9: Padding on panelB[i ] 10: end for 11: Declare AIV padding complete and jump to line 21 12: for i = 0 to blocknumC do 13: UB_C ← MTE2( GM_C [i ]) //Load blockC from GM to UB 14: C2 = UB_C × UB_beta 15: Wait until AIC compute complete 16: UB_C1 ← MTE2( GM_C1[i ]) 17: C3 = UB_C1 × UB_al pha 18: UB_result = C2 + C3 19: GM_C [i ] ← MTE3(UB_result) 20: end for//End of GEMM AIC Instructions: 21: Wait until AIV padding complete 22: for i = 0 to blocknumC do 23: Compute col Idx and rowIdx 24: L1_A ← MTE2( panel A[rowIdx ]) 25: L1_B ← MTE2( panelB[col Idx ]) 26: for j = 0 to panel2blocknum do 27: L0_A ← MTE1( L1_A[ j]) 28: L0_B ← MTE1( L1_B[ j]) 29: L0_C += L0_A@L0_B //L0_C is FP32 precision 30: end for 31: GM_C1[i ] ← MTE3( L0_C ) //Store C1 to GM, convert FP32 to FP16 32: Declare AIC compute complete and jump to line 15 33: end for

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

8 of 20

## 4.2. Tiling Strategy Design in HGEMM

## 4.2.1. Parallelism Model and Single Core Model

This section demonstrates our tiling strategy in the proposed algorithm in detail. Tiling is critical to increasing parallelism and single thread performance on accelerating GEMMs. Usually, for a given matrix size, larger tile size decreases the parallelism since the number of tiles is decreased, while smaller tile size increases the parallelism and obtains better TLP. In work from Li et al. [24], a TLP model is introduced to quantize the parallelism in executing the GEMM. Considering batched GEMM scenarios where matrices are commonly batched along M or N directions, we define matrix Ci as the i-th single matrix which size is (Mi × Ni ), and the corresponding tiling size is (M0i × N0i ). Since SPMD instruction sets are used on Ascend NPU, determining the number of AI Cores required in execution is more critical. With consideration of non-aligned cases, for a given tiling strategy, aicore_num which stands for amounts of AI Core, as well as acc_loop which stands for rounds of accumulations along the K direction in calculation of a single panel, are obtained as follows: aicore_num =

M

N

∑(⌈ M0i ⌉ × ⌈ N0i ⌉) i

i

acc_loop = max (⌈

(2)

i

Ki ⌉) K 0i

(3)

In this work, we only consider batch execution of fixed size matrix, which means M and N are constant. Effective batch execution of variable matrix size (e.g., MAGMA vbatched) is left for future works. Also, M0 and N0 are constant because there is only one best suitable tiling strategy assigned to each matrix size. Thus, aicore_num and acc_loop can be further simplified as follows: aicore_num = ⌈

M N ⌉×⌈ ⌉×n M0 N0

acc_loop = ⌈

K ⌉ K0

(4)

(5)

where n stands for number of batches. We use M × N × K = 256 × 4096 × 512, M0 × N0 × 4096 K0 = 128 × 512 × 64, and n = 8 as an example, aicore_num = ⌈ 256 128 ⌉ × ⌈ 512 ⌉ × 8 = 128, indicating that 128 AI Cores in total will be participating in this example, and each AI Core will repeat accumulation ⌈ 512 64 ⌉ = 8 times in obtaining the result of a block of matrix C. However, previous work mainly sets K0 as a constant [24,49,50], which is likely results from GPU architecture. Moreover, in our proposed HGEMM, unlike thread-centric GPU that can perform multiplication and accumulation in a single SM, Vector units take charge of padding, matrix-scalar multiplication and element-wise accumulation operations, while Cube units take charge of matrix-matrix multiplication operations, indicating that data is transferred twice between Cube units and Vector units in calculating a single block of C, while data transfer in between is all conducted via off-chip GM. It can be inferred that there is little performance enhancement by only shrinking tile size since the times of accessing off-chip memory increases, despite the increase in aicore_num and parallelism. As a result, it is important to find a balance between increasing TLP and minimizing the need of data transfer between Cube units and Vector units.

## 4.2.2. Effects from Tiling Sizes Along M, N, and K Directions

Tiling Along M and N Directions As mentioned, tiling size along M and N directions equally affects TLP, while tiling size along the K direction affects loops of accumulation, where instruction-level parallelism

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

9 of 20

(ILP) counts more. To determine the optimal tiling sizes for diverse matrix dimensions on Ascend NPUs, it is essential to separately investigate the performance impacts of tiling size variations along the M (N) and K directions. Although the selection of tiling sizes along these directions is not entirely independent in real-world deployments, we adopt a simplifying assumption in this performance characterization stage: M0 (N0 ) and K0 are treated as independent variables. This assumption facilitates the clear identification of performance trends associated with changes in the tiling size of a single dimension, which is critical for informing the design of a robust self-adaptive tiling strategy algorithm in subsequent work. We conclude the tiling strategy from previous studies [24,49,50] and apply the combination of M0 and N0 to Ascend NPU environment as Table 1, with all optimization strategies disabled temporarily. For single square matrix cases, we adopt different tiling strategies listed in Table 1 for testing, with K0 fixed at 8. This is conducted to keep in line with the configurations used in previous studies. As shown in Figure 4, the horizontal axis shows the GFlops of single GEMM, and the vertical axis shows different matrix sizes where M = N = K. It reveals that for single square matrix cases where M, N, and K are greater than 256, small tiling size causes major drawbacks on performance, despite the increase in the number of AI Cores involved leading to better parallelism in theory. This is due to decline on memory access efficiency with the decrease in data size transferring between buffers. In addition, accesses to the GM cannot be executed asynchronously as long as addresses in GM fall within a consecutive 512-byte range, which is determined by hardware design, resulting in performance fluctuation. Table 1. Tiling Size for M0 and N0 .

index_mn

M0

N0

3000

16*16 32*32 64*64 128*128

2500 GFlops

2000 1500 1000

128 256 384 512 640 768 896 1024 Matrix size (M = N = K)

Figure 4. HGEMM performance under different M0 and N0 (K0 = 8).

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

10 of 20

It can also be discovered that for matrices where M, N, and K are smaller than 256, there is no significant influence on performance under different tiling sizes. This is because when executing such GEMM, data input and output is so small that there is always some AI Core left idle regardless of tiling sizes. Considering that the effect on performance from tiling size varies significantly between M, N, and K, more than 256 and no more than 256, we define the former one as general matrix, and the latter as small matrix. Tiling Along K Direction Previous research focus on increasing TLP by adjusting M0 and N0 , while there is relatively little focus on effect from K0 . However, considering the major difference in instruction sets as well as hardware architecture, it is also critical to investigate the effect on performance from tiling along the K direction under Ascend NPU environment, which determines the loops in accumulation. It is likely that performance utilization can also be obtained from reduced times of accumulation. To work out, we fix M0 = N0 = 32 and apply different K0 from 8 to 512, respectively, for single square matrices. This ensures block sizes of matrices can be fully accommodated within buffers. All optimization strategies are also disabled temporarily in this stage. As of Figure 5, it is clear that there is significant performance enhance with reduced loops along the K direction by increasing K0 . This is critical to the design of tiling size selection strategy which is explained in the following section.

15,000

GFlops

12,000 9000 6000 3000

128 256 384 512 640 768 896 1024 Matrix size (M = N = K)

Figure 5. HGEMM performance under different K0 (M0 = N0 = 32).

## 4.2.3. Tiling Strategy Algorithm Design

When designing tiling strategy, matters that should be considered are as follows: (i) the maximum output of matrix size for each AI Core is (256 × 128), or 32,768 elements in FP32 precision, and (ii) apart from determining suitable M0 and N0 , selection of K0 is also critical so as to reduce loops of accumulation and obtain better performance. We design a series of K0 as shown in Table 2. To obtain the best tiling strategy, we first consider larger K0 so as to reduce the loops of accumulation, which significantly contributes to performance enhancement. However, when M and N are also large, increasing M0 and N0 by sacrificing K0 to attempt to lower excessive number of AI Cores becomes more critical. The target of the tiling strategy is to strike a balance between lowering loops of accumulation and lowering the number of AI Cores involved if they exceed the threshold.

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

11 of 20

The algorithm uses two queues, namely queue A for K0 and queue B for combination of M0 and N0 . It consists of the following steps: 1.

2. 3.

4. 5.

Determine K0 selectable as listed in Table 2, depending on input of K, which should satisfy K0 < 2K, and put all available K0 into priority queue A where larger K0 is given higher priority. Pop K0 from priority queue A. Determine M0 and N0 selectable as listed in Table 1, where the corresponding index_mn must not exceed index_mn_max which is obtained from popped K0 , and put all available combination of M0 and N0 into priority queue B where smaller M0 and N0 combination is given higher priority. This is to ensure that each block for both input and output matrices does not overflow from L0A, L0B, and L0C buffers. Pop one combination of M0 and N0 from queue B and calculate aicore_num from Equation (4). Compare aicore_num with the threshold. If aicore_num is smaller than the threshold, current M0 , N0 , and K0 are selected as the final solution of the tiling size. If not, then (i) if corresponding combination is not the last element in queue B, pop the next combination in queue B and return to step 4, and (ii) if this is already the last element in queue B, the next K0 in queue A is popped, and one must return to step 3. Furthermore, if the corresponding K0 is already the last element in queue A, we will select current M0 , N0 , and K0 as the final solution, which should satisfy M0 × N0 × K0 = 256 × 128 × 128.

Table 2. Tiling Size for K0 .

index_k

K0

index_mn_max

1024

We use the example introduced in Section 1 where the matrix size is 2048 × 128 × 2048 and n = 1 to demonstrate our proposed tiling strategy algorithm. K0 selectable are 128, 256, 512, and 1024 as of Table 2. First, all selectable K0 are put into priority queue A. Then, we pop K0 = 1024 from queue A and the corresponding index_mn_max is 1, which indicates the first and second combination of M0 and N0 as Table 1 can be put into priority queue

## B. Next, index_mn = 0, where M0 = N0 = 16 is popped. aicore_num is 1024. For Atlas

300T A2 hardware configuration, we set the threshold to 20, and aicore_num is greater than the threshold; thus, we return to step 3 and pop index_mn = 1 where M0 = N0 = 32, and aicore_num becomes 256, which is still greater than the threshold. Since this is the last element in queue B, indicating none of the tiling strategy for M0 and N0 satisfies the threshold under this K0 , we pop the next element in queue A where K0 = 512 with corresponding index_mn_max as 2 and return to step 2. By repeating several times, it is found that when index_mn = 3, the corresponding tiling size is M0 = N0 = 128, and aicore_num becomes 16 which satisfies the threshold. Thus, the final tiling size of this GEMM input is 128 × 128 × 256. To validate the global optimality of the proposed algorithm, we select three representative GEMM scenarios: regular matrices, tall-and-skinny matrices with dominant M dimension, and tall-and-skinny matrices with dominant K dimension, all with identical total arithmetic operations. All optimization strategies are disabled temporarily in this validation stage. As illustrated in Figure 6, the tiling combination generated by the tiling strategy algorithm coincides with that corresponding to the maximum performance

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

12 of 20

across all representative GEMM scenarios, thus verifying the global optimality of the tiling strategy algorithm. (a) 512 × 512 × 512

(c) 512 × 64 × 4096

(b) 4096 × 64 × 512

·104

GFLOPS

index_k

1.5 0.5

4 0

4 0

index_mn Figure 6. HGEMM performance over the joint tiling search space under typical scenarios: the tiling combination corresponding to the maximum performance is represented by a diamond, and the result derived from the tiling strategy algorithm by a star. Matrix dimensions are denoted as M × N × K.

## 4.3. Pipelining Optimizations on HGEMM

Since the optimal tiling strategy and tiling size selection criteria tailored for the Ascend NPU have been designed and implemented, this section focuses on the block-wise pipelining optimization as well as the hardware occupancy utilization of the proposed HGEMM. In our proposed GEMM, the sequence of major steps is as follows: (i) padding on matrix A and B on Vector units, (ii) matrix-matrix multiplication C1 = AB on Cube units, (iii) matrix-scalar multiplications C2 = βC1 , C3 = αAB on Vector units, and (iv) elementwise accumulation C = C2 + C3 on Vector units. However, for cases where the matrix is relatively small, the hardware computational capacity cannot be fully harnessed -- and this inadequacy is specifically reflected in the inevitable idling of AI Cores. Additionally, the bandwidth capability of the GM is expected to become a significant bottleneck limiting computational efficiency, unless sophisticatedly orchestrated pipelining is employed. To address these challenges, a series of optimization strategies including block-wise pipelining, ShuffleK and SplitK, have been designed and applied, where the strategies either enhance memory access efficiency or improve AI Core occupancy. The following sections elaborate on the design principles and hardware adaptation mechanisms of each strategy:

## 4.3.1. Block-Wise Pipelining Optimizations on HGEMM

As depicted in Figure 7, the HGEMM pipeline for single-block computation orchestrates a fused sequence of operations that seamlessly integrates MTE operations and Vector-unitsbased element-wise calculations with Cube-units-based matrix-matrix multiplications, capitalizing on the dual-stream architecture of Ascend NPU to enable concurrent execution. This approach alleviates bandwidth limitations by reducing accesses to GM and enhancing on-chip data reuse in the UB as well as L1 and L0 buffers. The procedure initiates with padding on the Vector units, before transferring padded panel A and panelB from GM to L1 buffer, with operations of prefetching next panel A and panelB from GM to double-buffered L1 buffer executed if available. The prefetch operation ensures consecutive MTE2-mode data transfer of panel A and panelB from GM, utilizing memory bandwidth ability. It is also obvious that consecutive matrix-matrix multiplication calculation is achieved through sophisticated pipelining, maximizing hardware computability. These operations are synchronized through hardware events to support pipelined processing, with double-buffering strategy, which alternates read/write between two parts of buffers, mitigating stalls.

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

13 of 20

Padding

Copy panelA from GM to L1 Copy panelB from GM to L1

Copy blockB from L1 to L0B

Copy blockA from L1 to L0A

…

L0C+=L0A@L0B Copy blockC1 from L0C to GM

Copy blockC1 from GM to UB Copy blockC from GM to UB

Element-wise operations

Copy result from UB to GM

1 2 Double buffer

Figure 7. Pipelining of the proposed HGEMM with double buffer and prefetch strategies.

## 4.3.2. ShuffleK: Eliminating Memory Access Conflicts in HGEMM

As previously mentioned, the bandwidth capability of the GM is expected to become a significant bottleneck limiting computational efficiency in HGEMM. To make things worse, determined by the hardware architecture, accesses to the GM cannot be executed asynchronously and must be performed serially, provided that all these addresses fall within a consecutive 512-byte range, even if their addresses are different from each other, causing significant drawback on memory access efficiency. The ShuffleK method is proposed to mitigate the issue of potential under-utilization of memory access efficiency. As an example, illustrated in Figure 8a, without implementing ShuffleK, multiple AI Cores are required to access to the same address to panel A in order to obtain the desired intermediate results, where asynchronous access is not supported by hardware architecture, causing low access efficiency. On the contrary, as presented in Figure 8b, the ShuffleK method reorders the distribution sequence of sub-tasks along the K direction in computing different blocks of matrix C so that different addresses to panel A can be accessed in parallel, breaking the uniform serial sub-task distribution pattern across AI Cores, thereby mitigating the occurrence of serial access to the GM and further improving overall memory access efficiency. N

K

Core 0 Core 1

K

Core 2 M0 M K0

Core 3

N0

(a) Without ShuffleK

(b) With ShuffleK

Figure 8. ShuffleK mechanism principle and memory access differences with and without ShuffleK implementation. The mechanism breaks the uniform serial sub-task distribution pattern and mitigates the occurrence of serial access to the GM.

## 4.3.3. SplitK: Utilizing AI Core Occupancy for Small Matrix Scenarios

Although the best tiling strategy for each matrix case is realized through a self-adaptive algorithm, the total computational load may still be insufficient to fully occupy all AI Cores

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

14 of 20

under small matrix scenarios, resulting in under-utilization of hardware resources that directly reduces the overall computational efficiency of HGEMM. To deal with insufficient workload, the SplitK method is raised. Specifically, the SplitK strategy mitigates the issue of computational under-utilization by partitioning the matrix multiplication task along the K dimension and distributing the sub-tasks across multiple AI Cores. This distribution is implemented to compute a single block of matrix C, thereby enhancing parallelism during the matrix multiplication phase. As depicted in Figure 9, the split sub-tasks are distributed to individual AI Cores for parallel computation. Each AI Core independently executes the full pipeline of operations (padding, Cube-based multiplication, Vector-based scalar operation, and accumulation) on its assigned sub-task. After all sub-tasks are completed, the intermediate results (i.e., submatrices of C) are element-wise accumulated to form the final output matrix C, with atomic instructions implemented. These atomic instructions ensure mutually exclusive access to shared memory regions where intermediate sub-matrices are stored, eliminating race conditions and guaranteeing the correctness of the aggregated final result while minimizing synchronization overhead. N

M0

K

Core 0 K

N0

Core 1 Core 2

M K0

Element-wise atomic add

Core 3

Figure 9. Principle of the SplitK method. The split sub-tasks are distributed to individual AI Cores for parallel computation, with atomic instructions implemented to eliminate race conditions and guarantee the correctness of the aggregated result.

## 5. Evaluation

## 5.1. Experimental Setup

In this section, the proposed HGEMM is evaluated. Huawei Atlas 300T A2 Training Card [51] designed by Huawei Technologies Co., Ltd., Shenzhen, China, is selected as the Ascend NPU environment. GemmExample based on CATLASS template [10] running on Huawei Atlas 300T A2 Training Card, as well as HGEMM from cuBLAS library running on Nvidia A800 GPU [52] are selected for comparison. Table 3 presents a more detailed description on hardware specifications as well as implementation details. Given the popularity and significance of HGEMM in a variety of AI tasks as well as benchmarks, our proposed HGEMM is evaluated under (i) general random workloads, (ii) benchmark-based workloads, and (iii) open-pre-trained-Transformers-based (OPTbased) workloads [53]. Values in elements in matrices A, B, and C as well as constant α, β are randomly generated between -1 and 1 in FP16 precision. All optimizations are enabled throughout the evaluation session. For each run, HGEMM execution is repeated 25 times where the first 20 times acts as warmup, and the average execution time of the last 5 times is taken as the result. With consideration that a single HGEMM accomplishes

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

15 of 20

2MNK arithmetic operations in total, the performance metric of TFLOPS is calculated as the following equation: 2×M×N×K TFLOPS = (6) totaltime × 1012 where M, N, and K represent the dimensions of the matrices, and totaltime is the total execution time (in seconds) of a single run of HGEMM. Table 3. Implementation details and hardware specifications for HGEMM performance evaluation.

Huawei Atlas 300T A2

Nvidia A800

Buffers Caches Memory Memory Bandwidth Theoretical FP16 Computability

L1 512 KB (per core) L2 192 MB

## 64 GB HBM2e

## 1.6 TB/s

## 280 TFLOPS

L1 192 KB (per SM) L2 40 MB

## 80 GB HBM2e

## 2.04 TB/s

## 312 TFLOPS 1

Programming languages Compilers Software version GEMM implementation

Ascend C Bisheng and gcc CANN 8.0.0

(1) Our proposed HGEMM

(2) GemmExample

C++ NVCC cuBLAS 12.6 cublasHgemm

With Tensor Core implementation.

## 5.2. HGEMM Performance on General Random Workloads

For general random workloads, 5000 synthetic GEMM tasks are generated, with matrix dimensions M, N, and K randomly sampled between 256 and 10,000, in order to assess robustness across varied matrix shapes. As listed in Table 4, our proposed HGEMM attains an average performance of 182.62 TFLOPS, achieving an average 3.56× speedup over GemmExample (based on CATLASS templates) under identical hardware configurations and an average 2.10× speedup over the cuBLAS implementation on the Nvidia A800 GPU. Additionally, as illustrated in Figure 10, significant performance fluctuation can be discovered on Nvidia GPU, which likely results from alignment issues. It further reveals that the padding operation integrated into the proposed HGEMM plays a critical role in enabling highly efficient execution across diverse matrix shapes and mitigating performance fluctuation, especially for scenarios where initial 512-byte alignment is not satisfied.

GemmExample cublasHgemm Our proposed HGEMM

TFLOPS

16 32 64 128 256 512 1024 2048 Arithmetic operations (×1012 )

Figure 10. Performance comparison of the proposed HGEMM under different general random workloads.

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

16 of 20

Table 4. HGEMM performance comparison under general random workloads.

Kernel

Hardware

Maximum Average TFLOPS TFLOPS

Average Speedup

GemmExample cublasHgemm Our proposed HGEMM

Huawei Atlas 300T A2 Nvidia A800 Huawei Atlas 300T A2

69.10 292.89 259.19

1.0× 1.7× 3.6×

51.25 86.86 182.62

## 5.3. HGEMM Performance on HPL-MxP-Based Benchmark Workloads

HPL-MxP is a mixed-precision benchmark which employs both a lower-precision LU factorization with a non-stationary iterative refinement based on generalized minimal residual method (GMRES), providing a unified framework for testing hardware capabilities relevant to both high-performance computing (HPC) and AI workloads [54]. With consideration of the implementation of HGEMM in HPL-MxP on Ascend NPU, we set M and N to vary between 128 and 25,600, while K varies between 128 and 768, with M, N, and K stick proportional to 128, in order to keep in line with the demand on trailing matrix update as well as multi-iteration-fused matrix update under the specified hardware environment [55]. It is worth pointing out that the trailing matrix update is the last stage in LU factorization; thus, the preparation stage of the HGEMM can be skipped so that only the matrix-matrix multiplication stage and element-wise accumulation stage are involved under HPL-MxP-based benchmark workloads. Due to the fact that HGEMM from cuBLAS library does not support kernel-level modifications by programmers, we only evaluate our proposed HGEMM under Ascend NPU environment in benchmark scenarios. As presented in Figure 11, high efficiency HGEMM is achieved as long as binding multiple iterations of trailing matrix update into single GEMM, with highest TFLOPS of 255.57, accounting for a utilization ratio of over 90% when binding 6 rounds of update in a single run, and 187.35 TFLOPS on average.

TFLOPS

iter=1 iter=2

iter=3 iter=4

iter=5 iter=6

10²

40² 70² 100² 130² 160² 190² Arithmetic operations (×iter×2×1283 )

Figure 11. Performance of the proposed HGEMM under different benchmark workloads on Ascend NPU.

## 5.4. HGEMM Performance on OPT-Inspired Workloads

It has already been a common sense that LLMs have shown remarkable capabilities for zero- and few-shot learning. The OPT family models are a suite of decoder-only pre-trained transformers, with a scale of parameters ranging from 125 M to 175 B [53]. For targeted evaluation, we focus on FFN-like shapes from OPT models, which satisfies hidden size

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

17 of 20

K = 7168 and intermediate size N = 28,672 with batch sizes M that vary between 8 and 512, and align with practical batched inference in production LLM deployments. Table 5 summarizes HGEMM performance under scaled OPT-based workloads. Evidently, our proposed HGEMM significantly outperforms GemmExample under identical hardware configurations, achieving an average 4.40× speedup. Additionally, while the cuBLAS implementation on Nvidia GPUs exhibits superior performance at small batch sizes, our proposed HGEMM on Ascend NPUs consistently outperforms cublasHgemm as batch sizes increase, and delivers comparable efficiency in bandwidth-limited LLM inference, with gains of up to 1.04× when M = 256. Table 5. HGEMM performance comparison under scaled OPT-based workloads (K = 7168, N = 28,672). The durations are reported in microseconds (us).

M

cublasHGEMM

GemmExample

Our Proposed HGEMM

TFLOPS

Duration

TFLOPS

Duration

TFLOPS

Duration

12.48 25.47 49.16 88.81 143.85 190.37 243.56

263.55 258.18 267.58 296.22 365.76 552.74 864.06

2.54 4.93 9.28 19.73 35.33 36.89 37.47

1292.42 1333.13 1417.23 1333.62 1489.37 2852.70 5617.02

5.97 12.86 26.13 52.37 104.72 197.55 244.00

550.90 511.33 503.34 502.37 502.40 532.67 862.50

## 6. Conclusions

As one of the most widely used high performance kernels, GEMM plays a cornerstone role in a variety of fields of AI applications. It is of great significance to design and implement high-efficiency low-precision GEMM on modern NPU environment as the trainings of CNNs and LLMs are gaining increasing popularity. In this work, HGEMM for Ascend NPU is presented that realizes cooperation between Cube units and Vector units to handle matrix-matrix multiplications and element-wise calculations, respectively. To obtain better parallelism, a self-adaptive tiling mechanism is developed, where impacts from M, N, and K directions are comprehensively considered. In addition, a series of optimization strategies including block-wise pipelining, ShuffleK and SplitK, are designed and implemented that eliminates low-efficiency memory access, further utilizing HGEMM performance on Ascend NPU environment. Evaluation results demonstrate that the proposed HGEMM achieves an average 3.56× speedup over GemmExample based on CATLASS templates under identical Ascend NPU configurations, 2.10× speedup relative to the cuBLAS implementation on the Nvidia A800 GPU under general random workloads; it also achieves a maximum computational utilization exceeding 90% under benchmark workloads. Moreover, while the proposed HGEMM significantly outperforms GemmExample, it delivers efficiency comparable to the cuBLAS implementation in OPT-based bandwidth-limited LLM inference workloads. Possible future work lies in applying our proposed GEMM under more general workloads, including variable batch sizes, different data layout patterns, as well as different memory access modes. In addition, HGEMM in this study is based on a single NPU execution condition. For the condition of multiple NPU execution, optimizing broadcast strategy, memory access mode, and overlap between computation and transmission also becomes critical, which may lead to a completely different realization of GEMM. The tiling strategy selection criteria is also inspiring in optimizing GEMM under different NPU hardware environment and can be further investigated in future study.

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

18 of 20

Author Contributions: Conceptualization, E.Z. and L.L.; methodology, E.Z.; validation, E.Z., P.X. and L.L.; formal analysis, E.Z.; writing -- original draft preparation, E.Z.; writing -- review and editing, P.X. and L.L.; visualization, E.Z.; supervision, L.L. All authors have read and agreed to the published version of the manuscript. Funding: This research received no external funding. Data Availability Statement: The raw data supporting the conclusions of this article will be made available by the authors on request. Conflicts of Interest: The authors declare no conflict of interest.

## References

1. 2. 3.

4. 5. 6. 7.

8. 9. 10. 11. 12.

13. 14. 15. 16.

17. 18.

19. 20.

Cicek, N.M.; Shen, X.; Ozturk, O. Energy Efficient Boosting of GEMM Accelerators for DNN via Reuse. ACM Trans. Des. Autom. Electron. Syst. 2022, 27, 1-26. [CrossRef] Drmač, Z. A LAPACK Implementation of the Dynamic Mode Decomposition. ACM Trans. Math. Softw. 2024, 50, 1-32. [CrossRef] Nair, H.; Vellaisamy, P.; Chen, A.; Finn, J.; Li, A.; Trivedi, M.; Shen, J.P. tuGEMM: Area-Power-Efficient Temporal Unary GEMM Architecture for Low-Precision Edge AI. In Proceedings of the 2023 IEEE International Symposium on Circuits and Systems (ISCAS), Monterey, CA, USA, 21-25 May 2023; pp. 1-5. [CrossRef] NVIDIA. cuBLAS (v12.5). Available online: https://docs.nvidia.com/cuda/archive/12.5.0 (accessed on 21 May 2024). Advanced Micro Devices, Inc. rocBLAS 4.1.2 Documentation. Available online: https://rocm.docs.amd.com/projects/rocBLAS/ en/docs-6.1.2/index.html (accessed on 4 June 2024). Xu, R.G.; Van Zee, F.G.; van de Geijn, R.A. Towards a Unified Implementation of GEMM in BLIS. In Proceedings of the 37th ACM International Conference on Supercomputing, ICS '23, Orlando, FL, USA, 21-23 June 2023; pp. 111-121. [CrossRef] Abdelfattah, A.; Haidar, A.; Tomov, S.; Dongarra, J. Novel HPC techniques to batch execution of many variable size BLAS computations on GPUs. In Proceedings of the International Conference on Supercomputing, ICS '17, Chicago, IL, USA, 13-16 November 2017. [CrossRef] Nvidia. CUDA Templates for Linear Algebra Subroutines. Available online: https://github.com/NVIDIA/cutlass (accessed on

## 29 October 2025).

Kerr, A.; Merrill, D.; Demouth, J.; Tran, J. CUTLASS: Fast Linear Algebra in CUDA C++. Nvidia, 5 December 2017. Available online: https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/ (accessed on 6 January 2026). Huawei. Catlass: CANN Templates for Linear Algebra Subroutines. Available online: https://gitcode.com/cann/catlass (accessed on 29 October 2025). Chen, Y.; Lu, L. AscQLUT: A Decode-Fused INT4 GEMM Kernel for Accelerating Low-Bit Quantized Matrix Multiplication via Lookup Tables on Ascend 910B NPU. preprint 2025. [CrossRef] Ma, Z.; Wang, H.; Feng, G.; Zhang, C.; Xie, L.; He, J.; Chen, S.; Zhai, J. Efficiently emulating high-bitwidth computation with low-bitwidth hardware. In Proceedings of the 36th ACM International Conference on Supercomputing, ICS '22, Virtual Event, 28-30 June 2022. [CrossRef] Hong, K.; Dai, G.; Xu, J.; Mao, Q.; Li, X.; Liu, J.; Chen, K.; Dong, Y.; Wang, Y. FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics. Mach. Learn. Syst. 2024, 6, 148-161. Touvron, H.; Martin, L.; Stone, K.; Albert, P.; Almahairi, A.; Babaei, Y.; Bashlykov, N.; Batra, S.; Bhargava, P.; Bhosale, S.; et al. Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv 2023, arXiv:2307.09288. [CrossRef] Dettmers, T.; Lewis, M.; Belkada, Y.; Zettlemoyer, L. GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale. Adv. Neural Inf. Process. Syst. 2022, 35, 30318-30332. Xia, H.; Zheng, Z.; Wu, X.; Chen, S.; Yao, Z.; Youn, S.; Bakhtiari, A.; Wyatt, M.; Zhuang, D.; Zhou, A.; et al. Quant-LLM: Accelerating the Serving of Large Language Models via FP6-Centric Algorithm-System Co-Design on Modern GPUs. In Proceedings of the 2024 USENIX Annual Technical Conference (USENIX ATC 24), Santa Clara, CA, USA, 10-12 July 2024; pp. 699-713. Xi, H.; Li, C.; Chen, J.; Zhu, J. Training Transformers with 4-bit Integers. Adv. Neural Inf. Process. Syst. 2023, 36, 49146-49168. Wu, X.; Li, C.; Yazdani Aminabadi, R.; Yao, Z.; He, Y. Understanding Int4 Quantization for Language Models: Latency Speedup, Composability, and Failure Cases. In Proceedings of the 40th International Conference on Machine Learning, PMLR, Honolulu, HI, USA, 23-29 July 2023; Volume 202, pp. 37524-37539. Abdelfattah, A.; Haidar, A.; Tomov, S.; Dongarra, J. Performance, Design, and Autotuning of Batched GEMM for GPUs. In High Performance Computing; Kunkel, J.M., Balaji, P., Dongarra, J., Eds.; Springer: Cham, Switzerland, 2016; pp. 21-38. Dongarra, J.; Hammarling, S.; Higham, N.J.; Relton, S.D.; Valero-Lara, P.; Zounon, M. The Design and Performance of Batched BLAS on Modern High-Performance Computing Systems. Procedia Comput. Sci. 2017, 108, 495-504. [CrossRef]

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

21.

22. 23.

24.

25. 26. 27. 28.

29.

30. 31.

32.

33.

34. 35. 36.

37. 38. 39. 40.

41.

19 of 20

Abdelfattah, A.; Costa, T.; Dongarra, J.; Gates, M.; Haidar, A.; Hammarling, S.; Higham, N.J.; Kurzak, J.; Luszczek, P.; Tomov, S.; et al. A Set of Batched Basic Linear Algebra Subprograms and LAPACK Routines. ACM Trans. Math. Softw. 2021, 47, 1-23. [CrossRef] Jiang, L.; Yang, C.; Ma, W. Enabling Highly Efficient Batched Matrix Multiplications on SW26010 Many-core Processor. ACM Trans. Archit. Code Optim. 2020, 17, 1-23. [CrossRef] Mijić, N.; Davidović, D. Batched matrix operations on distributed GPUs with application in theoretical physics. In Proceedings of the 2022 45th Jubilee International Convention on Information, Communication and Electronic Technology (MIPRO), Opatija, Croatia, 23-27 May 2022; pp. 293-299. [CrossRef] Li, X.; Liang, Y.; Yan, S.; Jia, L.; Li, Y. A coordinated tiling and batching framework for efficient GEMM on GPUs. In Proceedings of the 24th Symposium on Principles and Practice of Parallel Programming, PPoPP '19, Washington, DC, USA, 16-20 February 2019; pp. 229-241. [CrossRef] Ernst, D.; Hager, G.; Thies, J.; Wellein, G. Performance engineering for real and complex tall & skinny matrix multiplication kernels on GPUs. Int. J. High Perform. Comput. Appl. 2021, 35, 5-19. [CrossRef] Amrouch, H.; Zervakis, G.; Salamin, S.; Kattan, H.; Anagnostopoulos, I.; Henkel, J. NPU Thermal Management. IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst. 2020, 39, 3842-3855. [CrossRef] Georgie, P. What Is an NPU? Here's Why Everyone's Suddenly Talking About Them; Digital Trends Media Group: Portland, OR, USA,

## 27 December 2023.

Lee, K.J. Chapter Seven - Architecture of neural processing unit for deep neural networks. In Hardware Accelerator Systems for Artificial Intelligence and Machine Learning; Kim, S., Deka, G.C., Eds.; Elsevier: Amsterdam, The Netherlands, 2021; Volume 122, Advances in Computers, pp. 217-245. [CrossRef] Liao, H.; Tu, J.; Xia, J.; Liu, H.; Zhou, X.; Yuan, H.; Hu, Y. Ascend: A Scalable and Unified Architecture for Ubiquitous Deep Neural Network Computing: Industry Track Paper. In Proceedings of the 2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA), Virtually, 27 February-3 March 2021; pp. 789-801. [CrossRef] Hoffmann, J.; Borgeaud, S.; Mensch, A.; Buchatskaya, E.; Cai, T.; Rutherford, E.; de Las Casas, D.; Hendricks, L.A.; Welbl, J.; Clark, A.; et al. Training Compute-Optimal Large Language Models. arXiv 2022, arXiv:2203.15556. [CrossRef] Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A.N.; Kaiser, L.u.; Polosukhin, I. Attention is All you Need. In Advances in Neural Information Processing Systems; Guyon, I., Luxburg, U.V., Bengio, S., Wallach, H., Fergus, R., Vishwanathan, S., Garnett, R., Eds.; Curran Associates, Inc.: Red Hook, NY, USA, 2017; Volume 30. Guo, H.; Guo, N.; Meinel, C.; Yang, H. Low-bit CUTLASS GEMM Template Auto-tuning using Neural Network. In Proceedings of the 2024 IEEE International Symposium on Parallel and Distributed Processing with Applications (ISPA), Kaifeng, China, 30 October-2 November 2024; pp. 394-401. [CrossRef] Xue, Y.; Liu, Y.; Nai, L.; Huang, J. V10: Hardware-Assisted NPU Multi-tenancy for Improved Resource Utilization and Fairness. In Proceedings of the 50th Annual International Symposium on Computer Architecture, ISCA '23, Orlando, FL, USA, 17-21 June 2023. [CrossRef] Wang, C.; Pang, W.; Wu, X.; Jun, G.; Romero, L.; Taka, E.; Marculescu, D.; Nowatzki, T.; Vasireddy, P.; Melber, J.; et al. Can Asymmetric Tile Buffering Be Beneficial? arXiv 2025, arXiv:2511.16041. [CrossRef] Hovhannisyan, A. Optimizing DGEMM Using Vectorized Micro-Kernels and Memory-Aware Parallelization. In Proceedings of the Computer Science and Information Technologies (CSIT) Workshop, CSIT 2025, London, UK, 26-27 July 2025. [CrossRef] Zhang, Z.; Wang, H.; Xu, H.; Yang, D.; Zhou, X.; Cheng, D. HyTiS: Hybrid Tile Scheduling for GPU GEMM with Enhanced Wave Utilization and Cache Locality. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC '25, St. Louis, MO, USA, 16-21 November 2025; pp. 1604-1618. [CrossRef] Rivera, C.; Chen, J.; Xiong, N.; Zhang, J.; Song, S.L.; Tao, D. TSM2X: High-performance tall-and-skinny matrix-matrix multiplication on GPUs. J. Parallel Distrib. Comput. 2021, 151, 70-85. [CrossRef] Tang, H.; Komatsu, K.; Sato, M.; Kobayashi, H. Efficient Mixed-Precision Tall-and-Skinny Matrix-Matrix Multiplication for GPUs. Int. J. Netw. Comput. 2021, 11, 267-282. [CrossRef] Park, G.; Park, B.; Kim, M.; Lee, S.; Kim, J.; Kwon, B.; Kwon, S.J.; Kim, B.; Lee, Y.; Lee, D. LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models. arXiv 2024, arXiv:2206.09557. Heo, G.; Lee, S.; Cho, J.; Choi, H.; Lee, S.; Ham, H.; Kim, G.; Mahajan, D.; Park, J. NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, La Jolla, CA, USA, 27 April-1 May 2024; Volume 3, pp. 722-737. [CrossRef] Hu, H.; Xiao, B.; Sun, S.; Yin, J.; Zhang, Z.; Luo, X.; Jiang, C.; Xu, W.; Jia, X.; Liu, X.; et al. LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC '25, St. Louis, MO, USA, 16-21 November 2025; pp. 1619-1630. [CrossRef]

https://doi.org/10.3390/computers15010039

Computers 2026, 15, 39

42.

43. 44. 45. 46. 47.

48.

49. 50. 51. 52. 53. 54. 55.

20 of 20

Sadasivan, H.; Ozturk, M.E.; Osama, M.; Millette, C.; Rai, A.; Podkorytov, M.; Afaganis, J.; Huang, C.; Zhang, J.; Liu, J. Stream-K++: Adaptive GPU GEMM Kernel Selection and Scheduling for AI Using Bloom Filters. In High Performance Computing; Neuwirth, S., Paul, A.K., Weinzierl, T., Carson, E.C., Eds.; Springer: Cham, Switzerland, 2026; pp. 480-493. Taka, E.; Roesti, A.; Melber, J.; Vasireddy, P.; Denolf, K.; Marculescu, D. Striking the Balance: GEMM Performance Optimization Across Generations of Ryzen AI NPUs. arXiv 2025, arXiv:2512.13282. [CrossRef] Huawei. Non-Contiguous-to-Contiguous Conversion (Vector Operators)-Basic Tuning-Operator Computation Perform. Huawei,

## 7 March 2024.

Huawei. AI Core-Background Knowledge-TBE&AI CPU Operator Development-Operator development-7.0.0-CANN commercial edition-Ascend Documentation-Ascend Community. Huawei, 6 Feburary 2024. Huawei. Hardware Architecture-Operator development-8.0.RC2.alpha003-CANN community edition-Ascend DocumentationAscend Community. Huawei, 25 June 2024. (In Chinese) Anderson, A.; Vasudevan, A.; Keane, C.; Gregg, D. High-Performance Low-Memory Lowering: GEMM-based Algorithms for DNN Convolution. In Proceedings of the 2020 IEEE 32nd International Symposium on Computer Architecture and High Performance Computing (SBAC-PAD), Hilo, HI, USA, 13-15 November 2020; pp. 99-106. [CrossRef] Han, Q.; Hu, Y.; Yu, F.; Yang, H.; Liu, B.; Hu, P.; Gong, R.; Wang, Y.; Wang, R.; Luan, Z.; et al. Extremely Low-bit Convolution Optimization for Quantized Neural Network on Modern Computer Architectures. In Proceedings of the 49th International Conference on Parallel Processing, ICPP '20, Edmonton, AB, Canada, 17-20 August 2020. [CrossRef] Yang, Z.; Lu, L.; Wang, R. A batched GEMM optimization framework for deep learning. J. Supercomput. 2022, 78, 13393. [CrossRef] Nath, R.; Tomov, S.; Dongarra, J. An Improved Magma Gemm For Fermi Graphics Processing Units. Int. J. High Perform. Comput. Appl. 2010, 24, 511-515. [CrossRef] Huawei. Atlas 300T A2 Training Card User Guide 03. Available online: https://support.huawei.com/enterprise/en/doc/EDOC1 100338863/5549b5ec/performance?idPath=23710424|251366513|22892968|252309113|254184749 (accessed on 24 October 2023). Nvidia. NVIDIA A800 40GB Active Graphics Card. Available online: https://www.nvidia.com/en-us/products/workstations/ a800 (accessed on 24 October 2023). Zhang, S.; Roller, S.; Goyal, N.; Artetxe, M.; Chen, M.; Chen, S.; Dewan, C.; Diab, M.; Li, X.; Lin, X.V.; et al. OPT: Open Pre-trained Transformer Language Models. arXiv 2022, arXiv:2205.01068. [CrossRef] Dongarra, J.; Luszczek, P. HPL-MxP benchmark: Mixed-precision algorithms, iterative refinement, and scalable data generation. Int. J. High Perform. Comput. Appl. 2025. [CrossRef] Xue, W.; Yang, K.; Liu, Y.; Fan, D.; Xu, P.; Tian, Y. Unlocking High Performance with Low-Bit NPUs and CPUs for Highly Optimized HPL-MxP on Cloud Brain II. In Proceedings of the SC24: International Conference for High Performance Computing, Networking, Storage and Analysis, Atlanta, GA, USA, 17 November 2024; pp. 1-16. [CrossRef]

Disclaimer/Publisher's Note: The statements, opinions and data contained in all publications are solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting from any ideas, methods, instructions or products referred to in the content.

https://doi.org/10.3390/computers15010039
