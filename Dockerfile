# --- 核心变更 ---
# 不再使用 python:3.10-slim (白板)
# 改用 PyTorch 官方镜像 (自带 torch 2.1.0 和 CUDA 环境)
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# 设置工作目录
WORKDIR /app

# 复制依赖清单 (此时里面已经没有 torch 了)
COPY requirements.txt .

# 安装剩余的小依赖 (fastapi 等，几秒钟就能下完)
# 使用清华源，速度快
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制代码
COPY . .

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]