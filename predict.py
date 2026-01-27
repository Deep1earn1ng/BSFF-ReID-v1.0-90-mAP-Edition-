import os
import random
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import warnings
from matplotlib import rcParams
import matplotlib.font_manager as fm
import time

warnings.filterwarnings('ignore')

# --- 引入你的模型和重排序工具 ---
from modeling.baseline import BaselineAMGN
from utils.re_ranking import re_ranking

# --- 配置部分 ---
CONFIG = {
    'DATA_ROOT': '/home/deeplearn1ng/PyCharmMiscProject/DataSets/Market-1501-v15.09.15',
    'MODEL_PATH': '/home/deeplearn1ng/PyCharmMiscProject/3_86.99mAP/logs/Remark_4/best_model_mAP.pth',
    'NUM_CLASSES': 751,
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'BATCH_SIZE': 64,
    'SAVE_RESULT': True,
    'FEATURE_CACHE': True,
    'CACHE_PATH': './gallery_feats_cache.pth',

    # 训练时的尺寸
    'INPUT_SIZE': [384, 128],

    'USE_RERANKING': True,
    'USE_TTA': True
}


def safe_load_image(img_path):
    try:
        return Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"⚠️ 跳过损坏图片 {img_path}: {str(e)[:50]}")
        return None


def load_model():
    print(f"正在加载模型: {CONFIG['MODEL_PATH']} ...")
    try:
        model = BaselineAMGN(num_classes=CONFIG['NUM_CLASSES'], last_stride=1)
        state_dict = torch.load(CONFIG['MODEL_PATH'], map_location=CONFIG['DEVICE'])
        if 'module.' in list(state_dict.keys())[0]:
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        model.to(CONFIG['DEVICE'])
        model.eval()
        print("✅ 模型加载成功！")
        return model
    except Exception as e:
        raise Exception(f"❌ 模型加载失败: {e}")


def get_transform():
    return T.Compose([
        T.Resize(CONFIG['INPUT_SIZE']),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def extract_features_batch(model, img_paths, transform, batch_size=32):
    model.eval()
    all_feats = []

    for i in tqdm(range(0, len(img_paths), batch_size), desc="批量提取特征"):
        batch_paths = img_paths[i:i + batch_size]
        batch_imgs = []

        for path in batch_paths:
            img = safe_load_image(path)
            if img is None: continue
            img = transform(img)
            batch_imgs.append(img)

        if len(batch_imgs) == 0: continue

        batch_tensor = torch.stack(batch_imgs).to(CONFIG['DEVICE'])

        with torch.no_grad():
            if CONFIG['USE_TTA']:
                # TTA: 原图 + 翻转
                feat1 = model(batch_tensor)[0]
                feat2 = model(torch.flip(batch_tensor, [3]))[0]
                batch_feats = (feat1 + feat2) / 2
            else:
                batch_feats = model(batch_tensor)[0]

        all_feats.append(batch_feats.cpu())

    if len(all_feats) > 0:
        all_feats = torch.cat(all_feats, dim=0)
    else:
        all_feats = torch.tensor([])

    return all_feats


def compute_ap(query_pid, query_camid, gallery_pids, gallery_camids, indices):
    indices = indices
    pred_pids = np.array(gallery_pids)[indices]
    pred_camids = np.array(gallery_camids)[indices]

    match_mask = (pred_pids == query_pid) & (pred_camids != query_camid)
    # Market-1501 标准: pid=-1 也是 junk
    junk_mask = ((pred_pids == query_pid) & (pred_camids == query_camid)) | (pred_pids == -1)

    ap = 0.0
    intersect_size = 0
    junks = 0

    for i in range(len(indices)):
        if junk_mask[i]:
            junks += 1
            continue

        if match_mask[i]:
            intersect_size += 1
            precision = intersect_size / (i + 1 - junks)
            ap += precision

    if intersect_size == 0:
        ap = 0.0
    else:
        ap = ap / intersect_size

    return ap


# --- 【新增】DBA: 数据库增强 ---
def perform_dba(gallery_feats, top_k=5, alpha=0.5):
    """
    Database Augmentation (DBA)
    gallery_feats: [N, d] on GPU
    """
    print(f"🚀 正在执行 Database Augmentation (DBA), top_k={top_k}...")

    # 为了避免显存爆炸 (19732x19732 矩阵约 1.5GB，通常 4070Ti 可直接跑，若不行需分块)
    # 这里直接矩阵运算
    sim_mat = torch.mm(gallery_feats, gallery_feats.t())  # [N, N]

    # 找到 Gallery 自己内部的前 K 个邻居
    _, indices = torch.topk(sim_mat, k=top_k, dim=1)  # [N, k]

    # 融合邻居特征
    # mean_neighbor: [N, d]
    mean_neighbor = torch.mean(gallery_feats[indices], dim=1)

    # 更新 Gallery 特征
    new_gallery = gallery_feats + alpha * mean_neighbor

    return torch.nn.functional.normalize(new_gallery, dim=1, p=2)


# --- AQE: 查询扩展 ---
def perform_aqe(query_feats, gallery_feats, top_k=10, alpha=0.5):
    """
    Average Query Expansion (AQE)
    """
    print(f"🚀 正在执行 Query Expansion (AQE), top_k={top_k}...")
    sim_mat = torch.mm(query_feats, gallery_feats.t())
    _, indices = torch.topk(sim_mat, k=top_k, dim=1)

    mean_neighbor = torch.mean(gallery_feats[indices], dim=1)
    new_query = query_feats + alpha * mean_neighbor

    return torch.nn.functional.normalize(new_query, dim=1, p=2)


def evaluate_all(model, transform, query_dir, gallery_dir):
    print("\n========== 开始全数据集评估 (DBA + AQE + Re-ranking) ==========")

    query_files = sorted([f for f in os.listdir(query_dir) if f.endswith('.jpg')])
    gallery_files = sorted([f for f in os.listdir(gallery_dir) if f.endswith('.jpg')])

    print(f"Query: {len(query_files)}, Gallery: {len(gallery_files)}")

    query_paths = [os.path.join(query_dir, f) for f in query_files]
    gallery_paths = [os.path.join(gallery_dir, f) for f in gallery_files]

    query_pids = [int(f.split('_')[0]) for f in query_files]
    query_camids = [int(f.split('_')[1][1]) for f in query_files]
    gallery_pids = [int(f.split('_')[0]) for f in gallery_files]
    gallery_camids = [int(f.split('_')[1][1]) for f in gallery_files]

    # --- 缓存逻辑 ---
    if CONFIG['FEATURE_CACHE'] and os.path.exists(CONFIG['CACHE_PATH']):
        print(f"📦 尝试加载缓存: {CONFIG['CACHE_PATH']}")
        try:
            cache_data = torch.load(CONFIG['CACHE_PATH'])
            if len(cache_data['feats']) == len(gallery_files):
                gallery_feats = cache_data['feats']
                print("✅ 缓存加载成功！")
            else:
                print("⚠️ 缓存数量不匹配，将重新提取...")
                gallery_feats = None
        except:
            gallery_feats = None
    else:
        gallery_feats = None

    if gallery_feats is None:
        print("🚀 提取 Gallery 特征...")
        gallery_feats = extract_features_batch(model, gallery_paths, transform, CONFIG['BATCH_SIZE'])
        if CONFIG['FEATURE_CACHE']:
            torch.save({'feats': gallery_feats}, CONFIG['CACHE_PATH'])

    print("🚀 提取 Query 特征...")
    query_feats = extract_features_batch(model, query_paths, transform, CONFIG['BATCH_SIZE'])

    # ====================================================
    # 【核心提分流程】
    # 流程: 移至GPU -> 归一化 -> DBA -> 归一化 -> AQE -> 归一化 -> Re-ranking
    # ====================================================

    print(f"⚡ 将特征移动到设备: {CONFIG['DEVICE']}...")
    query_feats = query_feats.to(CONFIG['DEVICE'])
    gallery_feats = gallery_feats.to(CONFIG['DEVICE'])

    # 1. 初始归一化
    query_feats = torch.nn.functional.normalize(query_feats, dim=1, p=2)
    gallery_feats = torch.nn.functional.normalize(gallery_feats, dim=1, p=2)

    # 2. 【新增】执行 DBA (Database Augmentation)
    # top_k=5, alpha=0.5 是经验值，比较稳
    gallery_feats = perform_dba(gallery_feats, top_k=5, alpha=0.5)

    # 3. 执行 AQE (Query Expansion)
    # 因为有了 DBA，Gallery 质量变好了，AQE 可以稍微看远一点，top_k 设为 10
    gallery_feats = torch.nn.functional.normalize(gallery_feats, dim=1, p=2)  # DBA后再次归一化
    query_feats = perform_aqe(query_feats, gallery_feats, top_k=10, alpha=0.5)

    # 4. 计算距离 (Re-ranking)
    # AQE 后再次归一化
    query_feats = torch.nn.functional.normalize(query_feats, dim=1, p=2)

    if CONFIG['USE_RERANKING']:
        print("🚀 [Optimization] 启用 Re-ranking (Aggressive: k1=50, k2=10, λ=0.5)...")
        dist_mat = re_ranking(query_feats, gallery_feats, k1=50, k2=10, lambda_value=0.5)
    else:
        print("📊 使用标准余弦距离...")
        dist_mat = torch.mm(query_feats, gallery_feats.t()).cpu().numpy()
        dist_mat = 1 - dist_mat

    print("📉 正在排序...")
    indices = np.argsort(dist_mat, axis=1)

    # ====================================================

    aps = []
    ranks = {1: 0, 5: 0, 10: 0}
    num_queries = len(query_pids)

    for i in tqdm(range(num_queries), desc="计算指标"):
        ap = compute_ap(query_pids[i], query_camids[i], gallery_pids, gallery_camids, indices[i])
        aps.append(ap)

        pred_pids = np.array(gallery_pids)[indices[i]]
        pred_camids = np.array(gallery_camids)[indices[i]]

        match_mask = (pred_pids == query_pids[i]) & (pred_camids != query_camids[i])
        # Junk Mask 逻辑
        junk_mask = ((pred_pids == query_pids[i]) & (pred_camids == query_camids[i])) | (pred_pids == -1)

        valid_rank = 0
        hit = False
        for j in range(len(pred_pids)):
            if junk_mask[j]: continue
            valid_rank += 1
            if match_mask[j]:
                hit = True
                break

        if hit:
            for k in ranks.keys():
                if valid_rank <= k:
                    ranks[k] += 1

    mAP = np.mean(aps)
    rank1 = ranks[1] / num_queries
    rank5 = ranks[5] / num_queries
    rank10 = ranks[10] / num_queries

    print(f"\n========== 最终评估结果 (DBA+AQE+RR) ==========")
    print(f"mAP: {mAP:.2%}")
    print(f"Rank-1: {rank1:.2%}")
    print(f"Rank-5: {rank5:.2%}")
    print(f"Rank-10: {rank10:.2%}")
    print("==============================================")

    return mAP, rank1, rank5, rank10, indices, dist_mat


if __name__ == '__main__':
    # 因为引入了 DBA，Gallery 特征会发生变化，所以尽量不要用之前的缓存
    # 或者你需要明白缓存的是"原始特征"，DBA是在加载后实时计算的
    # 为了保险起见，如果 INPUT_SIZE 没变，可以复用缓存；这里逻辑是复用原始特征提取结果

    model = load_model()
    transform = get_transform()

    query_dir = os.path.join(CONFIG['DATA_ROOT'], 'query')
    gallery_dir = os.path.join(CONFIG['DATA_ROOT'], 'bounding_box_test')

    evaluate_all(model, transform, query_dir, gallery_dir)