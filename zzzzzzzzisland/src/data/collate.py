# src/data/collate.py
import math

import torch


def collate_pad_with_feats(batch, pad_id=0, default_mge_dim=0, pad_to_multiple_of=None):
    """
    支持三种 dataset item 形式：

    (A) 旧版：
        (input_ids, attention_mask, bio_feats, y)

    (B) 带 MGE：
        (input_ids, attention_mask, bio_feats, mge_feats, y)

    (C) 带 MGE + composition：
        (input_ids, attention_mask, bio_feats, mge_feats, comp_feats, y)

    返回：
      input_ids: (B, Lmax)
      attention_mask: (B, Lmax)
      bio_feats: (B, bio_dim)
      mge_feats: (B, mge_dim)  # 如果 batch 没带 mge，则返回全0
      comp_feats: (B, comp_dim)  # 如果 batch 没带 composition，则返回 (B, 0) 空张量
      y: (B,)
    """
    item_len = len(batch[0])
    if item_len not in (4, 5, 6):
        raise ValueError(f"Unexpected batch item length={item_len}, expect 4, 5, or 6.")

    if item_len == 4:
        input_ids_list, attn_list, bio_list, y_list = zip(*batch)
        mge_list = None
        mge_dim = int(default_mge_dim)
        comp_list = None
        comp_dim = 0
    elif item_len == 5:
        input_ids_list, attn_list, bio_list, mge_list, y_list = zip(*batch)
        mge_dim = mge_list[0].shape[-1]
        comp_list = None
        comp_dim = 0
    else:
        input_ids_list, attn_list, bio_list, mge_list, comp_list, y_list = zip(*batch)
        mge_dim = mge_list[0].shape[-1]
        comp_dim = comp_list[0].shape[-1]

    B = len(batch)
    max_len = max(x.size(0) for x in input_ids_list)
    if pad_to_multiple_of is not None and int(pad_to_multiple_of) > 1:
        multiple = int(pad_to_multiple_of)
        max_len = int(math.ceil(max_len / multiple) * multiple)

    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)

    for i, (ids, mask) in enumerate(zip(input_ids_list, attn_list)):
        L = ids.size(0)
        input_ids[i, :L] = ids
        attention_mask[i, :L] = mask

    bio_feats = torch.stack(bio_list, dim=0).float()

    if mge_list is None:
        mge_feats = torch.zeros((B, mge_dim), dtype=torch.float32)
    else:
        mge_feats = torch.stack(mge_list, dim=0).float()

    if comp_list is None:
        comp_feats = torch.zeros((B, comp_dim), dtype=torch.float32)
    else:
        comp_feats = torch.stack(comp_list, dim=0).float()

    y = torch.stack(y_list, dim=0).view(-1).float()

    return input_ids, attention_mask, bio_feats, mge_feats, comp_feats, y
