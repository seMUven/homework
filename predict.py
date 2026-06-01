import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

# ================== 1. 定义网络结构（必须和训练时一致） ==================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# ================== 2. 加载模型 ==================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = Net()
net.load_state_dict(torch.load("cifar10_model.pth", map_location=device))
net.to(device)
net.eval()

print("✅ 模型加载成功")

# ================== 3. 类别名称 ==================
classes = [
    "飞机", "汽车", "鸟", "猫", "鹿",
    "狗", "青蛙", "马", "船", "卡车"
]

# ================== 4. 图像预处理 ==================
transform = transforms.Compose([
    transforms.Resize((32, 32)),      # CIFAR-10 是 32x32
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

# ================== 5. 加载图片 ==================
img_path = "test_horse2.jpg"  # 改成你的图片路径

if not os.path.exists(img_path):
    raise FileNotFoundError(f"找不到图片: {img_path}")

image = Image.open(img_path).convert("RGB")
image = transform(image).unsqueeze(0)  # 增加 batch 维度
image = image.to(device)

# ================== 6. 推理 ==================
with torch.no_grad():
    output = net(image)
    _, predicted = torch.max(output, 1)
    class_id = predicted.item()

# ================== 7. 输出结果 ==================
print(f"📷 预测类别编号: {class_id}")
print(f"📌 预测结果: {classes[class_id]}")