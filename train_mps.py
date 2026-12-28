import copy
import time
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms



patch_size = 4
grid_size = 32 // patch_size
embedding_dim = 64
momentum = 0.998
learning_rate = 1e-3
total_steps = 10000



def make_2d_sincos_positions(grid_size, dim):
    """Return [grid_size**2, dim] in row-major patch order."""
    if dim % 4 != 0:
        raise ValueError("The embedding dimension must be divisible by 4")
    y, x = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )
    freq = 1.0 / (
        10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    )
    x = x.reshape(-1, 1) * freq
    y = y.reshape(-1, 1) * freq
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)


def fixed_position_embedding(position_values, device):
    # Construct nn.Embedding in the same order as the old code so the other
    # modules retain their seeded random initialization.
    embedding = nn.Embedding(position_values.shape[0], position_values.shape[1])
    with torch.no_grad():
        embedding.weight.copy_(position_values)
    return embedding.to(device).requires_grad_(False)



torch.manual_seed(0)
device = torch.device("mps")
all_indices = torch.arange(64, device=device)
print("训练设备：", device)



# ---------- 数据与遮挡位置 ----------

dataset = datasets.CIFAR10(
    root="data",
    train=True,
    download=False,
    transform=transforms.ToTensor(),
)


# ---------- 创建 context 分支：只创建一次 ----------
patch_embedding = nn.Linear(48, embedding_dim).to(device)
position_values = make_2d_sincos_positions(grid_size, embedding_dim)
position_embedding = fixed_position_embedding(position_values, device)

encoder_layer = nn.TransformerEncoderLayer(
    d_model=embedding_dim,
    nhead=4,
    dim_feedforward=128,
    dropout=0.0,
    batch_first=True,
)
context_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2).to(device)


# ---------- 创建 predictor：只创建一次 ----------
predictor_position_embedding = fixed_position_embedding(position_values, device)

predictor_layer = nn.TransformerDecoderLayer(
    d_model=embedding_dim,
    nhead=4,
    dim_feedforward=128,
    dropout=0.0,
    batch_first=True,
)
predictor = nn.TransformerDecoder(predictor_layer, num_layers=1).to(device)


# ---------- 创建 target 分支：只复制一次 ----------
target_patch_embedding = copy.deepcopy(patch_embedding)
target_position_embedding = copy.deepcopy(position_embedding)
target_encoder = copy.deepcopy(context_encoder)

for module in (
    target_patch_embedding,
    target_position_embedding,
    target_encoder,
):
    module.requires_grad_(False)


# ---------- 优化器与 EMA：只设置一次 ----------
trainable_modules = [
    patch_embedding,
    position_embedding,
    context_encoder,
    predictor_position_embedding,
    predictor,
]

optimizer = torch.optim.AdamW(
    [p for module in trainable_modules for p in module.parameters()],
    lr=learning_rate,
)

ema_pairs = [
    (patch_embedding, target_patch_embedding),
    (position_embedding, target_position_embedding),
    (context_encoder, target_encoder),
]


probe_images = torch.stack([dataset[i][0] for i in range(64)]).to(device)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
loader_iter = iter(loader)
start_time = time.perf_counter()

# ---------- 每一批都重新计算前向、loss 和更新 ----------
for step in range(total_steps):
    try:
        images, _ = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)  # 一轮走完后，重新打乱并开始下一轮
        images, _ = next(loader_iter)
    batch_size = images.shape[0]
    images = images.to(device)

    # top = torch.randint(0, grid_size - 3 + 1, ()).item()
    # left = torch.randint(0, grid_size - 3 + 1, ()).item()
    # target_indices = [
    #     row * grid_size + col
    #     for row in range(top, top + 3)
    #     for col in range(left, left + 3)
    # ]
    # target_index_tensor = torch.tensor(target_indices, device=device)

    target_indices = []
    N = 2

    for _ in range(N):
        while True:
            top = torch.randint(0, grid_size - 3 + 1, ()).item()
            left = torch.randint(0, grid_size - 3 + 1, ()).item()

            candidate = [
                row * grid_size + col
                for row in range(top, top + 3)
                for col in range(left, left + 3)
            ]

            # 两块不重叠
            if set(candidate).isdisjoint(target_indices):
                target_indices.extend(candidate)
                break

            # target_indices.extend(candidate)
            # break

    target_index_tensor = torch.tensor(target_indices, device=device)   


    visible = torch.ones(64, dtype=torch.bool, device=device)
    visible[target_index_tensor] = False
    visible_indices = torch.where(visible)[0]

    # [B, 3, 32, 32] -> [B, 64, 48]
    patches = (
        images.unfold(2, patch_size, patch_size)
        .unfold(3, patch_size, patch_size)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(batch_size, 64, 48)
    )

    # context 分支只接收可见patch
    context_patches = patches[:, visible, :]  # [B, 55, 48]
    context_tokens = (
        patch_embedding(context_patches)
        + position_embedding(visible_indices)
    )  # [B, 55, 64]
    context_features = context_encoder(context_tokens)

    # predictor 需要知道要预测哪 9 个位置
    target_queries = predictor_position_embedding(
        target_index_tensor
    ).unsqueeze(0).expand(batch_size, -1, -1)  # [B, 9, 64]

    predicted_features = predictor(
        tgt=target_queries,
        memory=context_features,
    )  # [B, 9, 64]

    # target 分支看完整图片，提供那 9 个位置的目标特征
    with torch.no_grad():
        all_tokens = (
            target_patch_embedding(patches)
            + target_position_embedding(all_indices)
        )  # [B, 64, 64]

        all_features = target_encoder(all_tokens)
        all_features = F.layer_norm(all_features, (all_features.size(-1),))
        target_features = all_features[:, target_index_tensor, :]  # [B, 9, 64]

    loss = F.smooth_l1_loss(predicted_features, target_features)



    
    if (step + 1) % 100 == 0:
        with torch.no_grad():
            same_position_mean = target_features.mean(dim=0, keepdim=True)
            simple_loss = F.smooth_l1_loss(
                same_position_mean.expand_as(target_features).contiguous(),
                target_features.contiguous(),
            )
        print(
            f"进度 {step + 1}/{total_steps} | "
            f"实际 loss={loss.item():.8f} | "
            f"同位置均值基准={simple_loss.item():.8f} | "
            f"目标跨图片 std={target_features.std(dim=0).mean().item():.6f}"
        )





    # 通过梯度更新 context 分支与 predictor
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 通过 EMA 更新 target 分支
    with torch.no_grad():
        for online_module, target_module in ema_pairs:
            for online_param, target_param in zip(
                online_module.parameters(),
                target_module.parameters(),
            ):
                target_param.mul_(momentum).add_(
                    online_param, alpha=1 - momentum
                )

torch.save(
    {
        "target_patch_embedding": target_patch_embedding.state_dict(),
        "target_position_embedding": target_position_embedding.state_dict(),
        "target_encoder": target_encoder.state_dict(),
    },
    f"jepa_checkpoint_{total_steps}.pt",
)

print("实际参数更新次数：", step + 1)
