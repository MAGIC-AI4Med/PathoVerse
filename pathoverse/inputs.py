"""Compose feature tokens and text into left-padded Qwen3.5 sequences."""

import torch
from torch.nn.utils.rnn import pad_sequence

IGNORE = -100
IMAGE = -200


def pad_embeddings(sequences, labels=None):
    # Reversing before/after pad_sequence provides differentiable left padding.
    embeds = pad_sequence([x.flip(0) for x in sequences], batch_first=True).flip(1)
    lengths = torch.tensor([len(x) for x in sequences], device=embeds.device)
    positions = torch.arange(embeds.shape[1], device=embeds.device)[None] - (
        embeds.shape[1] - lengths[:, None]
    )
    mask = positions >= 0
    result = dict(
        inputs_embeds=embeds,
        attention_mask=mask,
        position_ids=positions.clamp_min(0).unsqueeze(0).expand(4, -1, -1),
    )
    if labels is not None:
        result["labels"] = pad_sequence(
            [x.flip(0) for x in labels], batch_first=True, padding_value=IGNORE
        ).flip(1)
    return result


def compose(llm, batch, patch_tokens, wsi_tokens, patch_keep, wsi_keep, vision_ids):
    embedding = llm.get_input_embeddings()
    device, dtype = embedding.weight.device, embedding.weight.dtype
    boundaries = embedding(torch.tensor(vision_ids, device=device))
    sequences, targets = [], []
    image_rows = batch["image_batch_indices"].tolist()
    for b in range(len(batch["input_ids"])):
        valid = batch["attention_mask"][b]
        ids, labels = batch["input_ids"][b][valid], batch["labels"][b][valid]
        image_indices = [i for i, row in enumerate(image_rows) if row == b]
        slots = (ids == IMAGE).nonzero().flatten().tolist()
        if patch_tokens is not None and len(slots) != len(image_indices):
            raise ValueError(
                f"Sample {b}: {len(slots)} image placeholders, {len(image_indices)} feature grids"
            )
        pieces, supervision = [], []
        cursor, inserted_wsi = 0, False

        def append(values, label=None):
            pieces.append(values.to(dtype=dtype))
            supervision.append(
                label
                if label is not None
                else torch.full((len(values),), IGNORE, device=device)
            )

        for j, slot in enumerate(slots):
            append(embedding(ids[cursor:slot]), labels[cursor:slot])
            if wsi_tokens is not None and wsi_keep[b] and not inserted_wsi:
                append(wsi_tokens[b])
                inserted_wsi = True
            if patch_tokens is not None and patch_keep[b]:
                append(boundaries[:1])
                tokens = patch_tokens[image_indices[j]]
                append(tokens)
                append(boundaries[1:])
            cursor = slot + 1
        append(embedding(ids[cursor:]), labels[cursor:])
        if wsi_tokens is not None and wsi_keep[b] and not inserted_wsi:
            count = len(wsi_tokens[b])
            pieces.insert(0, wsi_tokens[b].to(dtype=dtype))
            supervision.insert(0, torch.full((count,), IGNORE, device=device))
        sequences.append(torch.cat(pieces))
        targets.append(torch.cat(supervision))
    return pad_embeddings(sequences, targets)
