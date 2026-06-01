import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
import time

# 1. 数据生成
# 使用 sklearn 生成 100 个二维数据点，噪声为 20
X, y = make_regression(n_samples=100, n_features=1, noise=20, random_state=42)
# 将数据转换为二维数组形式 (n, 1) 以便后续计算，y 也需要 reshape
X = X.flatten()
y = y.flatten()

# 2. 初始化模型参数
w = 0.0  # 权重 (斜率)
b = 0.0  # 偏置 (截距)
learning_rate = 0.01  # 学习率，控制步长
n_iterations = 100  # 迭代次数
loss_history = []    # 记录损失变化，用于绘图

# 3. 模型训练与参数更新（梯度下降法）
print("开始训练...")
start_time = time.time()

for i in range(n_iterations):
    # 前向传播：计算预测值 y_pred = w * X + b
    y_pred = w * X + b
    
    # 计算损失（均方误差 MSE）
    loss = np.mean((y_pred - y) ** 2)
    loss_history.append(loss)
    
    # 计算梯度
    dw = 2 * np.mean(X * (y_pred - y))  # 对 w 的偏导
    db = 2 * np.mean(y_pred - y)        # 对 b 的偏导
    
    # 参数更新（梯度下降）
    w = w - learning_rate * dw
    b = b - learning_rate * db
    
    # 每 10 轮打印一次损失
    if (i + 1) % 10 == 0:
        print(f"Iteration {i+1}/{n_iterations}, Loss: {loss:.4f}, w: {w:.4f}, b: {b:.4f}")

end_time = time.time()
print(f"训练完成，耗时: {end_time - start_time:.4f} 秒")

# 4. 可视化训练过程和结果
plt.figure(figsize=(12, 5))

# 子图 1：训练过程（损失函数变化）
plt.subplot(1, 2, 1)
plt.plot(range(n_iterations), loss_history, marker='o', linestyle='-')
plt.title('Training Loss (MSE)')
plt.xlabel('Iterations')
plt.ylabel('Mean Squared Error')
plt.grid(True)

# 子图 2：拟合结果可视化
plt.subplot(1, 2, 2)
plt.scatter(X, y, color='blue', label='Data Points')  # 原始数据点
plt.plot(X, w * X + b, color='red', linewidth=2, label='Fitted Line')  # 拟合直线
plt.title('Linear Regression Fit')
plt.xlabel('Feature X')
plt.ylabel('Target y')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 输出最终参数
print(f"\n最终参数: w = {w:.4f}, b = {b:.4f}")
print(f"拟合方程: y = {w:.4f} * x + {b:.4f}")