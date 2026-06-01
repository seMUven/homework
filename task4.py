import os

# 1. 解决 OMP 报错 (必须保留)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time



def main():
    # 2. 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的设备: {device}")

    # 3. 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 4. 【关键修改点】加载本地数据集
    # 这里的 root='./data' 指向的是包含 cifar-10-batches-py 文件夹的目录
    # download=False 表示不再从网上下载
    try:
        print("正在从本地加载数据集...")
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, 
                                                download=False, transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, 
                                                  shuffle=True, num_workers=0)

        testset = torchvision.datasets.CIFAR10(root='./data', train=False, 
                                               download=False, transform=transform)
        testloader = torch.utils.data.DataLoader(testset, batch_size=128, 
                                                 shuffle=False, num_workers=0)
        print("数据集加载成功！")
    except RuntimeError:
        print("\n[错误] 未在 ./data 目录下找到数据集。")
        print("请确保 ./data/cifar-10-batches-py/ 文件夹存在并包含数据文件。")
        return

    # 5. 定义模型
    class SimpleCNN(nn.Module):
        def __init__(self):
            super(SimpleCNN, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2, 2)
            )
            self.classifier = nn.Sequential(
                nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
                nn.Linear(256, 10)
            )
        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    model = SimpleCNN().to(device)

    # 6. 任务要求: 初始学习率 0.2
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.2)

    # 7. 训练过程 (200 个 epoch)
    num_epochs = 200
    print(f"开始训练，共计 {num_epochs} 个 epoch...")
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Avg Loss: {running_loss/len(trainloader):.4f}")

    print(f"训练总耗时: {(time.time() - start_time)/60:.2f} 分钟")

    # 8. 产出: 记录训练精度
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print("\n--- 任务最终产出 ---")
    print(f"训练完成后的训练精度: {100 * correct / total:.2f}%")
    print("-------------------")

if __name__ == '__main__':
    main()