import os                        # 操作系统接口（用于环境变量）

# ==================== 1. 环境设置 ====================
# 解决 OpenMP 冲突，防止多个线程库冲突导致程序卡死
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ==================== 导入所需要的库 ====================
import torch                     # PyTorch 核心库
import torch.nn as nn            # 神经网络相关（层，损失函数）
import torch.nn.functional as F  # 激活函数，池化等
import torch.optim as optim      # 优化器（SGD，Adam等）
import torchvision               # 计算机视觉工具包
import torchvision.transforms as transforms    # 图像预处理
import os



# 自动选择 GPU 或 CPU，如果有 NVIDIA 显卡，就用CUDA，否则用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ==================== 2. 数据加载 ====================
# Compose 用来把多个预处理操作串起来
transform = transforms.Compose([
    transforms.ToTensor(),       # 把图片转成PyTorch 张量（0~1）
    transforms.Normalize(
        (0.5, 0.5, 0.5),         # 每个通道的均值
        (0.5, 0.5, 0.5)          # 每个通道的标准差
        ),          # 把像素值从 [0,1] 映射到 [-1,1]
])

# ==================== 3. 加载训练集 ====================
# 注意：这里会自动检查 ./data 文件夹，如果已经有数据集就不会下载
trainset = torchvision.datasets.CIFAR10(
    root='./data',             # 数据集存放路径
    train=True,                # 使用训练集
    download=True,             # 如果本地没有就自动下载
    transform=transform)       # 应用上面的预处理

# Dataloader 用来按批次加载数据
trainloader = torch.utils.data.DataLoader(
    trainset,                  # 数据集
    batch_size=128,            # 每个 batch 128 张图片
    shuffle=True)              # 每个 epoch 打乱顺序（非常重要）

# ==================== 4. 加载训练集 ====================
testset = torchvision.datasets.CIFAR10(
    root='./data',            
    train=False,               # 使用测试集
    download=True, 
    transform=transform
    )
testloader = torch.utils.data.DataLoader(
    testset, 
    batch_size=128, 
    shuffle=False              # 测试集不需要打乱
    )

# ==================== 5. 定义神经网络结构 ====================
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        # 第一层卷积：输入 3 通道（RGB）
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)

        # 第二层卷积：输入 32 通道，输出 64 通道
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)

        # 最大池化层：2 × 2，把尺寸减半
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层 1：展平后的特征 → 512
        self.fc1 = nn.Linear(64 * 8 * 8, 512)

        # 全连接层 2： 512 → 10 （CIFAR-10 有 10个类别）
        self.fc2 = nn.Linear(512, 10)

    # 前向传播（数据是怎么在网络中流动的）
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))      # 卷积 + ReLU + 池化
        x = self.pool(F.relu(self.conv2(x)))      # 卷积 + ReLU + 池化
        x = x.view(x.size(0), -1)                 # 展平成向量
        x = F.relu(self.fc1(x))                   # 全连接 + ReLU
        return self.fc2(x)                        # 输出层 （logits）

# ==================== 6. 初始化模型并放到设备上 ====================
net = Net()                # 创建网络实例
net.to(device)             # 把模型放到 GPU 

# ==================== 7. 定义损失函数和优化器 ====================
criterion = nn.CrossEntropyLoss()                   # 交叉熵损失 （分类任务标准）
optimizer = optim.SGD(                              # 随机梯度下降
    net.parameters(),                               # 需要更新的参数
    lr=0.02                                          # 学习率
    )     

# ==================== 8. 训练模型 ====================
epochs = 200                                        # 训练轮数
print("开始训练...")
for epoch in range(epochs):
    net.train()                                     # 设置模型为训练模式（启用 Dropout / BatchNorm）
    running_loss = 0.0
    for inputs, labels in trainloader:
        # 把数据放到 GPU
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()                       # 清空上一轮的梯度
        outputs = net(inputs)                       # 前向传播
        loss = criterion(outputs, labels)           # 计算损失
        loss.backward()                             # 反向传播（计算梯度）
        optimizer.step()                            # 更新参数

        running_loss += loss.item()                 # 累加损失
    
    # 打印每个 epoch 的平均损失
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(trainloader):.4f}")

print("训练完成！")

# ==================== 9. 计算训练集精度 ====================
net.eval()                         # 设置为评估模式 （关闭 Dropout）

correct = 0
total = 0
with torch.no_grad():              # 不计算梯度（节省显存和时间）
    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = net(inputs)
        _, predicted = torch.max(outputs, 1)           # 取概率最大的类别
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

train_acc = 100 * correct / total
print(f"训练集精度 (Training Accuracy): {train_acc:.2f}%")

# ==================== 10. 计算测试集精度 ====================
correct = 0                           # 初始化变量，用来记录“预测正确”的样本数量
total = 0                             # 初始化变量，用来记录“总共测试”的样本数量
# 上下文管理器：在这个块里面，PyTorch 不会计算梯度（省显存、加速计算）
with torch.no_grad():
    for inputs, labels in testloader:    # 遍历训练集的数据加载器，每次取出一批图片（inputs）的对应的真实标签（labels）
        # 将数据（图片和标签）从 CPU 搬运到 GPU 
        inputs, labels = inputs.to(device), labels.to(device)
        
        outputs = net(inputs)            # 把图片输入神经网络 net ，得到网络输出的原始分数（logits）

        # torch.max(outputs,1): 在第一维度找最大值
        # _ 是最大值的具体数据（我们不需要）， predicted是最大值的索引（也就是预测的类别号）
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)          # 累加当前这批样本的数量（通常是 batch size，比如 128）

        # (predicted == labels)：生成一个布尔列表（True表示预测对了，False表示错了）
        # .sum()：把 True 当成 1，False 当成 0，求和得到正确的个数
        # .item()：把张量转换成普通的 Python 数字
        correct += (predicted == labels).sum().item()

test_acc = 100 * correct / total        # 计算准确率：(正确数 / 总数) * 100%
print(f"测试集精度 (Test Accuracy): {test_acc:.2f}%")

# ==================== 8. 保存模型 ====================
torch.save(net.state_dict(), "cifar10_model.pth")
print("模型已保存为 cifar10_model.pth")