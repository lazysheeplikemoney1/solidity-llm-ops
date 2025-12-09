from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import tiktoken
import os
from app.model import GPTLanguageModel, GPTConfig

# --- 配置 ---
# 自动定位到新生成的 BPE 模型
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
MODEL_PATH = os.path.join(project_root, "models", "solidity_gpt_bpe.pth")

DEVICE = "cpu"

# --- 全局变量 ---
model = None
enc = None  # 全局分词器


# --- 请求体 ---
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100


# --- 生命周期 ---
async def lifespan(app: FastAPI):
    global model, enc
    print(f">>> [System] Loading V2 BPE Model from {MODEL_PATH}...")

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found! Please run train_bpe.py first.")

    # 1. 初始化分词器 (Tiktoken)
    # 这就像给大脑装上了耳朵和嘴巴
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        print(f">>> [System] Tokenizer loaded. Vocab size: {enc.n_vocab}")
    except Exception as e:
        print(f"Error loading tiktoken: {e}")
        raise e

    # 2. 加载模型权重
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    config_data = checkpoint['config']

    # 实例化配置
    model_config = GPTConfig(
        vocab_size=config_data['vocab_size'],
        block_size=config_data['block_size'],
        n_layer=config_data['n_layer'],
        n_head=config_data['n_head'],
        n_embd=config_data['n_embd']
    )

    model = GPTLanguageModel(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    print(">>> [System] V2 Model loaded successfully.")

    yield
    print(">>> [System] Shutting down.")


app = FastAPI(lifespan=lifespan)


@app.post("/generate")
async def generate_text(req: GenerateRequest):
    if not model or not enc:
        raise HTTPException(status_code=500, detail="Model not initialized")

    try:
        # 1. 编码 (Encoding)
        # BPE 的优势：几乎支持所有字符，不需要过滤未知字符了
        context_ids = enc.encode(req.prompt)

        # 转换为 Tensor
        context_tensor = torch.tensor(context_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

        # 2. 推理 (Inference)
        with torch.no_grad():
            output_ids = model.generate(context_tensor, max_new_tokens=req.max_tokens)[0].tolist()

        # 3. 解码 (Decoding)
        # 只解码生成的新内容
        new_tokens = output_ids[len(context_ids):]
        generated_text = enc.decode(new_tokens)

        return {
            "prompt": req.prompt,
            "result": generated_text,
            "status": "success",
            "model_version": "v2-bpe"
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)