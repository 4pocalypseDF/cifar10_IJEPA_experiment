import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def extract_features(dataset, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    feature_batches = []
    label_batches = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            patches = (
                images.unfold(2, 4, 4)
                .unfold(3, 4, 4)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(images.shape[0], 64, 48)
            )
            tokens = (
                patch_embedding(patches)
                + position_embedding(positions)
            )
            features = encoder(tokens).mean(dim=1)  # [B, 64]

            feature_batches.append(features.cpu())
            label_batches.append(labels)

    return torch.cat(feature_batches), torch.cat(label_batches)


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

# 重建与预训练相同的 encoder
patch_embedding = nn.Linear(48, 64)
position_values = make_2d_sincos_positions(8, 64)
position_embedding = fixed_position_embedding(position_values, device)
layer = nn.TransformerEncoderLayer(
    d_model=64,
    nhead=4,
    dim_feedforward=128,
    dropout=0.0,
    batch_first=True,
)
encoder = nn.TransformerEncoder(layer, num_layers=2)

total_steps = 10000
checkpoint = torch.load(
    f"jepa_checkpoint_{total_steps}.pt", map_location="cpu", weights_only=True
)
patch_embedding.load_state_dict(checkpoint["target_patch_embedding"])
position_embedding.load_state_dict(checkpoint["target_position_embedding"])
encoder.load_state_dict(checkpoint["target_encoder"])

patch_embedding = patch_embedding.to(device).eval()
position_embedding = position_embedding.to(device).eval()
encoder = encoder.to(device).eval()
positions = torch.arange(64, device=device)


transform = transforms.ToTensor()

train_dataset = datasets.CIFAR10(
    root="data", 
    train=True, 
    download=False, 
    transform=transform
)
# train_subset = Subset(train_dataset, range(5000))

test_dataset = datasets.CIFAR10(
    root="data", 
    train=False, 
    download=False, 
    transform=transform
)

print("正在提取训练集特征...")
x_train, y_train = extract_features(train_dataset)
print("正在提取测试集特征...")
x_test, y_test = extract_features(test_dataset)

# 只用训练集统计量做标准化，避免从测试集获取训练信息
mean = x_train.mean(dim=0)
std = x_train.std(dim=0).clamp_min(1e-6)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# 只训练这个线性层；encoder 已经冻结
classifier = nn.Linear(64, 10)
optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.01)

for epoch in range(10000):
    logits = classifier(x_train)
    loss = F.cross_entropy(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"分类器 epoch {epoch + 1}: loss = {loss.item():.4f}")

with torch.no_grad():
    train_accuracy = (
        (classifier(x_train).argmax(dim=1) == y_train)
        .float().mean().item()
    )
    test_accuracy = (
        (classifier(x_test).argmax(dim=1) == y_test)
        .float().mean().item()
    )

print(f"训练集准确率：{train_accuracy:.2%}")
print(f"测试集准确率：{test_accuracy:.2%}")