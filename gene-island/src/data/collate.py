import torch
from torch.nn.utils.rnn import pad_sequence


def collate_pad_with_feats(batch, pad_id=0, default_mge_dim=0):
    """
    批处理函数：
    - input_ids 变长 padding
    - attention_mask 自动生成
    - bio_feats, mge_feats 堆叠为张量
    - label 堆叠
    """
    input_ids_list = []
    attn_list = []
    bio_list = []
    mge_list = []
    label_list = []

    for item_idx, item in enumerate(batch):
        # --- input_ids & attention_mask ---
        ids = item['input_ids'] if isinstance(item['input_ids'], torch.Tensor) else torch.tensor(item['input_ids'])
        input_ids_list.append(ids)
        attn_list.append(torch.ones(ids.shape[0], dtype=torch.long))

        # --- bio_feats ---
        bio = item['bio_feats']
        if not isinstance(bio, torch.Tensor):
            bio = torch.tensor(bio)
        bio_list.append(bio)

        # --- mge_feats ---
        mge = item.get('mge_feats', torch.zeros(default_mge_dim))
        if not isinstance(mge, torch.Tensor):
            # 尝试转换，若失败则用零向量
            try:
                mge = torch.tensor(mge, dtype=torch.float32)
            except Exception:
                mge = torch.zeros(default_mge_dim)
        # 保证至少是 1D 向量
        if mge.dim() == 0:
            mge = mge.unsqueeze(0)
        mge_list.append(mge)

        # --- label ---
        label = item['label']
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.float32)
        label_list.append(label)

    # padding input_ids
    padded_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
    # 自动生成 attention_mask（与 input_ids 等长）
    attn = torch.stack(attn_list, dim=0)
    # 若 attn 长度与 padded_ids 不一致，需补齐
    if attn.shape[1] != padded_ids.shape[1]:
        attn = torch.zeros_like(padded_ids, dtype=torch.long)
        for i, ids in enumerate(input_ids_list):
            attn[i, :ids.shape[0]] = 1

    # bio 堆叠
    bio = torch.stack(bio_list, dim=0)

    # mge 堆叠：需要处理维度不一致的情况
    if len(mge_list) > 0:
        # 所有 mge 张量的最后一维大小应该相同
        mge_dims = [m.shape[-1] if m.numel() > 0 else 0 for m in mge_list]
        if len(set(mge_dims)) > 1:
            raise ValueError(
                f"Inconsistent MGE feature dimensions in batch: {mge_dims}. "
                f"Please check your dataset (sample keys may help debug)."
            )
        mge_dim = mge_dims[0]
        # 将空张量（shape (0,)）处理成 (1,0) 或直接堆叠
        try:
            mge = torch.stack([m.reshape(-1, mge_dim) if m.numel() > 0 else torch.zeros(1, mge_dim) for m in mge_list], dim=0).squeeze(1)
        except Exception as e:
            raise RuntimeError(f"Failed to stack MGE features. {e}")
    else:
        mge = torch.zeros(len(batch), 0)

    labels = torch.stack(label_list, dim=0)

    return padded_ids, attn, bio, mge, labels