import torch
import numpy as np


def re_ranking(probFea, galFea, k1=20, k2=6, lambda_value=0.3):
    """
    K-reciprocal re-ranking 算法主函数
    :param probFea: Query特征 (M, dim)
    :param galFea: Gallery特征 (N, dim)
    :param k1, k2, lambda_value: 超参数
    :return: 重排序后的距离矩阵 (M, N)
    """
    # 将 Query 和 Gallery 特征拼接，统一计算
    query_num = probFea.size(0)
    all_num = query_num + galFea.size(0)
    feat = torch.cat([probFea, galFea])

    print("正在进行 Re-ranking 计算 (这可能需要一点时间)...")

    # 1. 计算原始欧氏距离 (Euclidean Distance)
    distmat = torch.pow(feat, 2).sum(dim=1, keepdim=True).expand(all_num, all_num) + \
              torch.pow(feat, 2).sum(dim=1, keepdim=True).expand(all_num, all_num).t()
    distmat.addmm_(feat, feat.t(), beta=1, alpha=-2)
    original_dist = distmat.cpu().numpy()

    # 消除数值误差导致的负数
    original_dist = np.maximum(original_dist, 0)
    # 归一化，如果不归一化，Jaccard距离和原始距离量级不同
    original_dist = original_dist / np.max(original_dist, axis=0)

    # 转置，方便后续计算
    original_dist = original_dist.T

    # 2. 计算 k-reciprocal 邻居
    V = np.zeros_like(original_dist).astype(np.float16)
    initial_rank = np.argsort(original_dist).astype(np.int32)

    # 获取每个样本的前 k1+1 个邻居
    # query_num = q_num
    # all_num = q_num + g_num

    # 对所有样本进行循环（这一步比较慢，但在 CPU 上通常比 GPU 显存溢出更安全）
    for i in range(all_num):
        # k-reciprocal neighbors
        forward_k_neigh_index = initial_rank[i, :k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]

        k_reciprocal_expansion_index = k_reciprocal_index
        for j in range(len(k_reciprocal_index)):
            candidate = k_reciprocal_index[j]
            candidate_forward_k_neigh_index = initial_rank[candidate, :int(np.round(k1 / 2)) + 1]
            candidate_backward_k_neigh_index = initial_rank[candidate_forward_k_neigh_index, :int(np.round(k1 / 2)) + 1]
            fi_candidate = np.where(candidate_backward_k_neigh_index == candidate)[0]
            candidate_k_reciprocal_index = candidate_forward_k_neigh_index[fi_candidate]
            if len(np.intersect1d(candidate_k_reciprocal_index, k_reciprocal_index)) > 2 / 3 * len(
                    candidate_k_reciprocal_index):
                k_reciprocal_expansion_index = np.append(k_reciprocal_expansion_index, candidate_k_reciprocal_index)

        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    # 3. 计算 Jaccard 距离
    original_dist = original_dist[:query_num,]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float16)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
        del V_qe

    del initial_rank

    # Jaccard distance = 1 - min(V_q, V_g)
    invIndex = []
    for i in range(all_num):
        invIndex.append(np.where(V[:, i] != 0)[0])

    jaccard_dist = np.zeros_like(original_dist, dtype=np.float16)

    for i in range(query_num):
        temp_min = np.zeros(shape=[1, all_num], dtype=np.float16)
        indNonZero = np.where(V[i, :] != 0)[0]
        indImages = [invIndex[ind] for ind in indNonZero]
        for j in range(len(indNonZero)):
            temp_min[0, indImages[j]] = temp_min[0, indImages[j]] + np.minimum(V[i, indNonZero[j]],
                                                                               V[indImages[j], indNonZero[j]])
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)

    # 4. 最终距离 = lambda * 原始距离 + (1 - lambda) * Jaccard距离
    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value

    # 切片，只保留 Query vs Gallery 的部分
    final_dist = final_dist[:query_num, query_num:]
    return final_dist