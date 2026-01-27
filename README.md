BSFF-ReID v1.0: Thesis Final (90%+ mAP Edition)
Project Title: Design and Implementation of Person Re-Identification Model Based on Background Suppression and Appearance Feature Fusion

项目题目： 基于背景抑制与表观特征融合的行人重识别模型设计与实现

Status: 🎓 Undergraduate Thesis Final Release

🚀 Release Highlights
This release represents the finalized code for the undergraduate thesis project. It implements a strong ReID baseline integrated with a novel Background Suppression Mechanism and Multi-Granularity Feature Fusion. The model achieves State-of-the-Art (SOTA) level performance on the Market-1501 dataset.

Performance on Market-1501:

mAP: ~90.0% - 91.0% (with full post-processing)

Rank-1: ~95.0%+

✨ Key Features & Innovations
1. Theoretical Framework: AMGN + IBN
Backbone: Integrated ResNet50-IBN-a to enhance domain invariance and robustness against style/background variations.

Architecture: Adopted the AMGN (Attention-based Multi-Granularity Network) structure, extracting both Global and Part-level (Head-Shoulder/Upper-Body) features.

2. Core Module: Explicit Background Suppression
Spatial Attention: Introduced a lightweight Spatial Attention module to generate a soft mask, re-weighting feature maps to focus on the human body.

Physics-Guided Loss: Designed a custom BackgroundSuppressionLoss (Gaussian-prior based) to explicitly penalize high activations in background regions.

3. Advanced Feature Fusion
Fusion Strategy: Concatenated Global and Part features into a unified representation (6144-dim).

BNNeck Optimization: Solved the "fusion training" issue by adding a dedicated fusion_classifier and Batch Normalization layer, ensuring the fused features are discriminative during training.

4. "Bag of Tricks" Integration
Loss Functions: CrossEntropy (Label Smooth) + Triplet Loss (Hard Mining) + Center Loss.

Data Augmentation: Random Erasing + ColorJitter (Brightness/Contrast/Saturation).

Post-Processing (The "Royal Flush"): - TTA: Test-Time Augmentation (Flip fusion).

DBA: Database Augmentation (Gallery self-refinement).

AQE: Average Query Expansion (Vectorized implementation).

Re-ranking: K-Reciprocal Encoding with aggressive parameters (k1=50, lambda=0.5).

🛠️ How to Run
1. Train the model:

Bash
python train.py
Configuration defined in configs/amgn_baseline.yml

2. Evaluate (with all optimizations):

Bash
python predict.py
Includes automatic device detection, caching, and full post-processing pipeline.

📂 File Structure
modeling/: Contains the ResNet-IBN backbone and the custom AMGN Head with Spatial Attention.

losses/: Implementations of Triplet, Center, and Background Suppression losses.

utils/re_ranking.py: Optimized Re-ranking algorithm.

visualize_cam.py: Tool to visualize the learned background suppression masks.

Author: [Deep_learn1ng]

Date: 2026-01-27
