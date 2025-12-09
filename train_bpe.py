import torch
import tiktoken
import os
from app.model import GPTLanguageModel, GPTConfig

# --- 1. 配置与数据准备 (递归扫描版) ---
print(">>> [System] 初始化 BPE 分词器...")
enc = tiktoken.get_encoding("cl100k_base")
vocab_size = enc.n_vocab

# 确保路径正确
# 无论你在哪里运行，强制定位到脚本所在目录下的 data/contracts
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "data", "contracts")

raw_text = ""
file_count = 0

print(f">>> [System] 正在扫描目录: {data_dir}")

if not os.path.exists(data_dir):
    print(f"[Error] 目录不存在: {data_dir}")
    print("请确保你把 OpenZeppelin 的文件夹放进了 data/contracts 里！")
    exit(1)

# --- 核心修正：使用 os.walk 进行递归遍历 ---
for root, dirs, files in os.walk(data_dir):
    for file in files:
        if file.endswith('.sol'):
            file_path = os.path.join(root, file)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    # 只有有内容的文件才算
                    if len(content) > 0:
                        raw_text += content + "\n\n"
                        file_count += 1
                        # 每扫描 50 个文件打印一次，避免刷屏
                        if file_count % 50 == 0:
                            print(f"    ...已加载 {file_count} 个文件 (当前: {file})")
            except Exception as e:
                print(f"    [Skip] 读取错误 {file}: {e}")

print("-" * 40)
print(f">>> 扫描结束。共加载文件: {file_count} 个")
print(f">>> 数据集总长度: {len(raw_text)} 字符")

# --- 阻断检查 ---
if len(raw_text) < 1000:
    print("\n[Fatal Error] 数据量严重不足！")
    print("可能原因：")
    print("1. 你下载的 OpenZeppelin 文件夹里没有 .sol 文件？")
    print(f"2. 你的文件夹路径放错了。脚本正在看这里: {data_dir}")
    print("请检查 data/contracts 文件夹下是否真的有子文件夹和代码。")
    exit(1)

# 编码
print(">>> [System] 正在进行 BPE 编码 (这可能需要一点时间)...")
data_ids = enc.encode(raw_text)
print(f">>> 数据集总 Token 数: {len(data_ids)}")

# 转换为 Tensor
data_tensor = torch.tensor(data_ids, dtype=torch.long)

# --- 2. 初始化模型 ---
config = GPTConfig(
    vocab_size=vocab_size,
    block_size=128,  # 这里可以稍微加大，因为 OpenZeppelin 代码比较长
    n_layer=4,
    n_head=4,
    n_embd=256  # 稍微加大脑容量
)
model = GPTLanguageModel(config)
print(f">>> 模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# --- 3. 训练循环 ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f">>> 使用设备: {device}")
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)  # 稍微降低学习率

print(">>> 开始 BPE 训练...")
model.train()

# 增加训练步数，因为数据变多了
max_steps = 500

for i in range(max_steps):
    if len(data_tensor) <= config.block_size:
        break

    ix = torch.randint(len(data_tensor) - config.block_size, (16,))  # batch_size=16
    x = torch.stack([data_tensor[i:i + config.block_size] for i in ix]).to(device)
    y = torch.stack([data_tensor[i + 1:i + config.block_size + 1] for i in ix]).to(device)

    logits, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % 50 == 0:
        print(f"Step {i}/{max_steps}, Loss: {loss.item():.4f}")

# --- 4. 保存 ---
os.makedirs("models", exist_ok=True)
save_path = "models/solidity_gpt_bpe.pth"

torch.save({
    'model_state_dict': model.state_dict(),
    'config': {
        'vocab_size': config.vocab_size,
        'block_size': config.block_size,
        'n_layer': config.n_layer,
        'n_head': config.n_head,
        'n_embd': config.n_embd,
        'tokenizer': 'cl100k_base'
    }
}, save_path)

print(f">>> [V2] OpenZeppelin 训练完成。模型已保存至: {save_path}")