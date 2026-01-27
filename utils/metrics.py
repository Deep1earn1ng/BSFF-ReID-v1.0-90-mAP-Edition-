import torch
import numpy as np

from .re_ranking import re_ranking


def evaluate(model, query_loader, gallery_loader, use_rerank=True, k1=20, k2=6, lambda_value=0.3):
    """
    标准的 ReID 评估函数：提取特征(含TTA) -> (重排序) -> 计算距离 -> 排序 -> 计算 mAP/CMC
    :param use_rerank: 是否开启重排序 (默认 True)
    :param k1, k2, lambda_value: Re-ranking 的超参数，可以在调用时调整
    """
    model.eval()
    qf, q_pids, q_camids = [], [], []
    gf, g_pids, g_camids = [], [], []

    print("正在提取 Query 特征 (启用 TTA: 原图+翻转图融合)...")
    with torch.no_grad():
        for imgs, pids, camids in query_loader:
            imgs = imgs.cuda()
            # TTA: 原图 + 翻转图
            feat1 = model(imgs)[0]
            feat2 = model(torch.flip(imgs, [3]))[0]
            features = (feat1 + feat2) / 2

            qf.append(features.cpu())
            q_pids.extend(pids)
            q_camids.extend(camids)

    print("正在提取 Gallery 特征 (启用 TTA: 原图+翻转图融合)...")
    with torch.no_grad():
        for imgs, pids, camids in gallery_loader:
            imgs = imgs.cuda()
            # TTA: 原图 + 翻转图
            feat1 = model(imgs)[0]
            feat2 = model(torch.flip(imgs, [3]))[0]
            features = (feat1 + feat2) / 2

            gf.append(features.cpu())
            g_pids.extend(pids)
            g_camids.extend(camids)

    qf = torch.cat(qf, 0)
    gf = torch.cat(gf, 0)
    q_pids = np.asarray(q_pids)
    q_camids = np.asarray(q_camids)
    g_pids = np.asarray(g_pids)
    g_camids = np.asarray(g_camids)

    print(f"Extracted features: Query {qf.shape}, Gallery {gf.shape}")

    # 3. 计算距离
    if use_rerank:
        print(f"🚀 启用 Re-ranking (k1={k1}, k2={k2}, λ={lambda_value})...")
        # 使用传入的参数进行计算
        distmat = re_ranking(qf, gf, k1=k1, k2=k2, lambda_value=lambda_value)
    else:
        print("使用标准欧氏距离计算...")
        m, n = qf.shape[0], gf.shape[0]
        distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
                  torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
        distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
        distmat = distmat.numpy()

    # 4. 计算 Metrics
    print("正在计算 mAP 和 Rank-k...")
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)

    return cmc, mAP


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """
    具体的指标计算逻辑 (无需修改，保持原样)
    """
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))

    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    # Compute CMC
    all_cmc = []
    all_AP = []
    num_valid_q = 0.

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            continue

        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])

        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)
        num_valid_q += 1.

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP