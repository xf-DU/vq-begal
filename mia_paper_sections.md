# Adaptive Sample Selection with Multi-Criteria Scoring for Efficient 3D Medical Image Segmentation

## 1. Introduction

Medical image segmentation plays a crucial role in clinical diagnosis and treatment planning. The emergence of foundation models, particularly the Segment Anything Model (SAM) and its medical adaptation SAM-Med3D, has shown promising results in interactive 3D medical image segmentation. However, training these large-scale models on diverse medical imaging datasets remains computationally expensive and resource-intensive, often requiring extensive GPU hours and memory resources.

A key challenge in training medical image segmentation models lies in the heterogeneity and redundancy present in large-scale medical datasets. Not all training samples contribute equally to model learning - some samples may be redundant, while others may contain critical information for learning complex anatomical structures. This observation motivates the need for intelligent sample selection strategies that can identify the most informative samples for training, thereby improving both training efficiency and model performance.

Recent advances in data-efficient learning have introduced gradient-based sample selection methods, such as LESS (Gradient LEarning-Based Sample Selection), which leverage gradient information to identify influential training samples. However, applying these methods directly to medical image segmentation faces unique challenges: (1) the high dimensionality of 3D medical images leads to prohibitive memory requirements for gradient computation; (2) medical images exhibit significant variations in organ sizes and anatomical structures that pure gradient-based methods may overlook; and (3) the training dynamics of interactive segmentation models require adaptive strategies that evolve with model performance.

In this work, we propose a novel adaptive sample selection framework that addresses these challenges through three key contributions:

1. **Multi-Criteria Influence Scoring**: We introduce a comprehensive scoring mechanism that combines gradient-based influence (G_i(t)), organ size characteristics (O_i), and diversity metrics (D_i(t)) to evaluate sample importance. This multi-faceted approach ensures balanced representation of both challenging cases and diverse anatomical structures.

2. **Stage-Adaptive Sample Selection (SASS)**: We design a three-stage training curriculum that dynamically adjusts the importance weights of different criteria based on training progress. The framework transitions from organ-driven selection in early training to gradient-dominated selection in later stages, aligning sample selection with the model's evolving learning needs.

3. **Memory-Efficient Implementation**: We develop practical solutions for gradient computation on 3D medical images, including dimension reduction through random projection, cross-validation based gradient aggregation, and intelligent caching mechanisms that enable training on dual-GPU systems.

Our extensive experiments on multi-modal 3D medical imaging datasets demonstrate that the proposed method achieves comparable or superior segmentation performance while using only 30% of the training data, significantly reducing computational costs and training time.

## 2. Methods

### 2.1 Overview

Our proposed framework consists of three main components: (1) a gradient extractor that efficiently computes sample influence scores, (2) an anatomy analyzer that evaluates organ-specific characteristics, and (3) an adaptive scoring mechanism that combines multiple criteria for sample selection. The overall architecture is illustrated in Figure 1.

### 2.2 Gradient-Based Influence Score G_i(t)

#### 2.2.1 Gradient Extraction

Given a pre-trained SAM-Med3D model with parameters θ, we compute the gradient of each training sample i with respect to the model's segmentation loss. For a sample (x_i, y_i) where x_i is the 3D medical image and y_i is the ground truth segmentation mask, we calculate:

```
g_i = ∇_θ L(f_θ(x_i), y_i)
```

where L is the combined Dice-Cross Entropy loss and f_θ represents the model's forward pass including the interactive click simulation.

#### 2.2.2 Dimension Reduction

Due to the high dimensionality of gradients in 3D medical image segmentation models (typically >100M parameters), we employ random projection to reduce computational complexity:

```
g_p = P^T g ∈ R^d
```

where P ∈ R^{N×d} is a random projection matrix with d << N, constructed using Rademacher random variables for computational efficiency.

#### 2.2.3 Cross-Validation Based Aggregation

To obtain robust influence scores, we employ K-fold cross-validation. For each fold k, we partition the training data into D_k^train and D_k^val, compute gradients on validation samples, and calculate influence scores:

```
G_i(t) = (1/K) Σ_{k=1}^K (1/|D_k^val|) Σ_{j∈D_k^val} ⟨g_i^p, g_j^p⟩
```

This formulation measures how well sample i's gradient aligns with validation gradients, indicating its potential contribution to generalization.

### 2.3 Organ-Based Scoring Components

#### 2.3.1 Organ Size Score O_i

Medical images often contain organs of vastly different sizes, from large structures like liver to small but critical structures like pancreas. We design an organ size score that prioritizes challenging small structures:

```
O_i = 1 / (1 + (S_i^α / β))
```

where S_i is the organ size in voxels, α = 0.5 is the transformation power, and β = 1000 is a scaling factor. This non-linear transformation ensures that smaller organs receive higher importance scores.

#### 2.3.2 Diversity Score D_i(t)

To encourage diverse organ representation and prevent over-sampling of common structures, we introduce a time-dependent diversity score:

```
D_i(t) = 1 / (1 + log(C_{organ(i)}(t) + 1))
```

where C_{organ(i)}(t) represents the count of samples with the same organ type already selected up to time t. This formulation progressively reduces the score for over-represented organs.

### 2.4 Stage-Adaptive Sample Selection (SASS)

#### 2.4.1 Three-Stage Training Curriculum

We divide the training process into three stages with adaptive weight adjustments:

**Stage 1: Foundation Learning (epochs 0-25)**
- Focus on establishing basic segmentation capabilities
- Weights: α_1 = 0.1, α_2 = 0.5, α_3 = 0.4
- Emphasizes organ size and diversity over gradient information

**Stage 2: Feature Refinement (epochs 25-80)**
- Gradual transition to gradient-based selection
- Dynamic weight adjustment: α_1 increases linearly from 0.1 to 0.6
- Activated only when validation Dice > 0.45 (gradient activation threshold)

**Stage 3: Fine-tuning (epochs 80-200)**
- Gradient-dominated selection for optimization
- Weights: α_1 = 0.6, α_2 = 0.2, α_3 = 0.2

#### 2.4.2 Adaptive Influence Score

The final influence score for each sample combines all components:

```
S_i = α_1(t) · G_i(t) + α_2(t) · O_i + α_3(t) · D_i(t)
```

where α_1(t), α_2(t), and α_3(t) are stage-dependent weights that sum to 1.

### 2.5 IoU-Guided Curriculum Learning

Within each training epoch, we further order selected samples based on their predicted difficulty using SAM-Med3D's IoU prediction head:

```
difficulty_i = 1 - IoU_pred_i
```

Samples are arranged from easy to hard within each mini-epoch, following curriculum learning principles to stabilize training.

### 2.6 Validation-Based Sample Reselection

To adapt to changing model dynamics, we implement a reselection strategy triggered by validation performance plateaus:

1. Monitor validation Dice score over recent epochs
2. Detect plateau when variance < threshold for patience epochs
3. Trigger reselection with updated gradient information
4. Maintain minimum interval between reselections to ensure stability

### 2.7 Implementation Details

#### 2.7.1 Memory-Efficient Gradient Computation

For 3D medical images, we implement several optimizations:
- Streaming gradient computation with chunked processing
- Gradient caching with staleness detection
- Mixed precision training with FP16 gradients
- Batch-wise gradient accumulation

#### 2.7.2 Multi-GPU Parallelization

We design a distributed gradient collection strategy:
- GPU 0: Full gradient computation and score aggregation
- GPU 1: Parallel gradient computation for subset
- File-based gradient sharing to avoid memory bottlenecks

## 3. Experiments

### 3.1 Experimental Setup

#### 3.1.1 Datasets

We evaluate our method on a diverse collection of 3D medical imaging datasets comprising:
- **Modalities**: CT and MRI scans
- **Organs**: 15+ different anatomical structures including liver, kidney, spleen, pancreas, heart, brain, lung, and various tumors
- **Total Samples**: Approximately 5,800 3D volumes
- **Data Split**: 80% training, 20% validation (fixed random split with seed 42)

#### 3.1.2 Implementation Details

- **Base Model**: SAM-Med3D with ViT-B backbone
- **Hardware**: Dual NVIDIA H20 GPUs (96GB each)
- **Training Settings**:
  - Batch size: 12 (with gradient accumulation steps: 20)
  - Learning rate: 8e-4 with MultiStepLR scheduler
  - Input size: 128×128×128 voxels
  - Training epochs: 200
  - Click simulation: 1-20 random clicks per iteration

#### 3.1.3 Baseline Methods

We compare our approach against:
1. **Random Selection**: Randomly sample 30% of training data
2. **Full Dataset**: Train on 100% of available data
3. **Pure Gradient Selection**: LESS-based selection without organ information
4. **Static Multi-Criteria**: Fixed weights without stage adaptation

### 3.2 Evaluation Metrics

- **Dice Similarity Coefficient (DSC)**: Primary metric for segmentation quality
- **Intersection over Union (IoU)**: Secondary segmentation metric
- **Training Efficiency**: GPU hours and memory consumption
- **Convergence Speed**: Epochs to reach target performance

### 3.3 Main Results

#### 3.3.1 Segmentation Performance

| Method | Data Used | Val Dice | Val IoU | Training Time |
|--------|-----------|----------|---------|---------------|
| Full Dataset | 100% | 0.812 ± 0.023 | 0.743 ± 0.031 | 72h |
| Random Selection | 30% | 0.751 ± 0.034 | 0.682 ± 0.042 | 22h |
| Pure Gradient | 30% | 0.783 ± 0.028 | 0.712 ± 0.036 | 25h |
| Static Multi-Criteria | 30% | 0.794 ± 0.026 | 0.724 ± 0.033 | 24h |
| **Ours (SASS)** | **30%** | **0.805 ± 0.024** | **0.736 ± 0.032** | **26h** |

Our method achieves 99.1% of full dataset performance while using only 30% of the data, representing a 2.78× speedup in training time.

#### 3.3.2 Organ-Specific Analysis

We analyze performance across different organ categories:

| Organ Type | Full Dataset | Ours (30%) | Performance Ratio |
|------------|--------------|------------|-------------------|
| Large Organs (Liver, Lung) | 0.854 | 0.847 | 99.2% |
| Medium Organs (Kidney, Spleen) | 0.812 | 0.803 | 98.9% |
| Small Organs (Pancreas, Vessels) | 0.743 | 0.731 | 98.4% |
| Tumors | 0.698 | 0.685 | 98.1% |

### 3.4 Ablation Studies

#### 3.4.1 Component Contribution

| Configuration | Val Dice | Δ vs Full |
|---------------|----------|-----------|
| Full Method | 0.805 | - |
| w/o Gradient Score (G_i) | 0.762 | -0.043 |
| w/o Organ Size (O_i) | 0.788 | -0.017 |
| w/o Diversity (D_i) | 0.791 | -0.014 |
| w/o Stage Adaptation | 0.786 | -0.019 |
| w/o IoU Curriculum | 0.798 | -0.007 |

#### 3.4.2 Selection Ratio Analysis

| Selection Ratio | Val Dice | Training Time | Efficiency |
|-----------------|----------|---------------|------------|
| 10% | 0.728 | 8h | High |
| 20% | 0.774 | 15h | High |
| **30%** | **0.805** | **26h** | **Optimal** |
| 40% | 0.810 | 35h | Moderate |
| 50% | 0.811 | 44h | Low |

### 3.5 Visualization and Analysis

#### 3.5.1 Sample Distribution Analysis

Analysis of selected samples reveals:
- **Epoch 0-25**: 68% small/medium organs, 32% large organs
- **Epoch 25-80**: Gradual shift to challenging cases
- **Epoch 80-200**: 45% boundary cases, 35% small structures, 20% typical cases

#### 3.5.2 Training Dynamics

- Validation Dice reaches 0.45 threshold at epoch 23-28
- Gradient activation enables faster convergence post-threshold
- Reselection triggered 3-4 times during 200 epochs
- Each reselection introduces 15-25% new samples

### 3.6 Computational Efficiency

| Metric | Full Dataset | Ours |
|--------|--------------|------|
| Peak GPU Memory | 89.3 GB | 68.7 GB |
| Gradient Computation | N/A | 2.3h (one-time) |
| Total Training Time | 72h | 26h + 2.3h |
| Energy Consumption | 100% | 39% |

### 3.7 Limitations and Future Work

1. **Initial Gradient Computation**: Requires 2-3 hours for initial gradient extraction
2. **Memory Requirements**: Still requires substantial GPU memory for 3D volumes
3. **Organ Detection**: Relies on path-based organ identification
4. **Fixed Architecture**: Designed specifically for SAM-Med3D architecture

Future work could explore:
- Online gradient estimation to eliminate initial computation
- Extension to other medical segmentation architectures
- Integration with active learning strategies
- Application to multi-task medical image analysis