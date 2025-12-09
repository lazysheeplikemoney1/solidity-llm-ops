import torch
import os
from app.model import GPTLanguageModel, GPTConfig

# --- 1. 配置 ---
# 确保这个路径下有你的数据，如果没有，搞个简单的字符串测试
data_path = "./data/input.txt"
# 为了演示，如果没文件，我直接造一点假数据
text = "function add(uint a, uint b) public view returns (uint) { return a + b; }" * 100

if os.path.exists(data_path):
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocab size: {vocab_size}")

# 2. 初始化模型
# 关键：这里使用了 Config 类，不需要全局变量了
config = GPTConfig(
    vocab_size=vocab_size,
    block_size=128,  # 为了快速演示，设小一点
    n_layer=4,
    n_head=4,
    n_embd=128
)
model = GPTLanguageModel(config)

# 3. 简单训练一下 (Dummy Training)
# 只要跑通，生成了权重文件即可，不需要真练很久
print("Starting dummy training...")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
data_tensor = torch.tensor([chars.index(c) for c in text], dtype=torch.long)

model.train()
for i in range(100):  # 跑50步意思一下
    # 简单的 batch
    ix = torch.randint(len(data_tensor) - config.block_size, (4,))
    x = torch.stack([data_tensor[i:i + config.block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1:i + config.block_size + 1] for i in ix])

    logits, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if i % 10 == 0:
        print(f"Step {i}, loss: {loss.item():.4f}")

# --- 4. 保存权重 (核心步骤) ---
# 必须先创建文件夹
os.makedirs("models", exist_ok=True)
save_path = "models/solidity_gpt.pth"

torch.save({
    'model_state_dict': model.state_dict(),
    # 必须保存 config，否则推理时不知道怎么初始化模型
    'config': {
        'vocab_size': config.vocab_size,
        'block_size': config.block_size,
        'n_layer': config.n_layer,
        'n_head': config.n_head,
        'n_embd': config.n_embd,
        'chars': chars  # 字符映射表必须保存！
    }
}, save_path)

print(f">>> 模型权重已保存至: {save_path}")