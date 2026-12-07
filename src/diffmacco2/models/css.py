import torch


def spatial_groups(grid=16, size=4):
    if grid < 1 or size < 1 or grid % size:
        raise ValueError("CSS size must divide the patch grid")
    return [[(r + dr) * grid + c + dc for dr in range(size) for dc in range(size)]
            for r in range(0, grid, size) for c in range(0, grid, size)]


def css_features(backbone, images, size=4, chunk_size=64):
    """Eq1-2: independent CLS+region sequence; original positions retained."""
    tokens = backbone.image_tokens(images)
    indices = torch.tensor(spatial_groups(backbone.grid, size), device=images.device)
    batch, _, width = tokens.shape
    patches = tokens[:, indices + 1, :]
    cls = tokens[:, :1, :].unsqueeze(1).expand(-1, indices.shape[0], -1, -1)
    sequences = torch.cat((cls, patches), dim=2).reshape(-1, indices.shape[1] + 1, width)
    # Chunking independent sequences does not change the training contrastive batch.
    features = torch.cat([backbone.encode_tokens(x) for x in sequences.split(chunk_size)], dim=0)
    return features.reshape(batch, indices.shape[0], -1)
