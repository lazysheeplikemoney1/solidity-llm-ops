import tiktoken

# 1. 模拟一段真实的 Solidity 代码
code = """
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract Token {
    string public name = "MyToken";
    function transfer(address to, uint amount) public {
        // logic
    }
}
"""

# --- 方案 A: 你现在的字符级分词 (Char-level) ---
chars = sorted(list(set(code)))
print(f"=== 方案 A: Character Level (当前方案) ===")
print(f"字典大小 (Vocab Size): {len(chars)} (仅包含出现的字符)")
encoded_char = [chars.index(c) for c in code]
print(f"编码后长度 (Sequence Length): {len(encoded_char)}")
print(f"前10个Token: {encoded_char[:10]}")
print("-" * 40)

# --- 方案 B: 工业级 BPE 分词 (GPT-4 标准) ---
# 使用 cl100k_base (ChatGPT 的编码器)
enc = tiktoken.get_encoding("cl100k_base")

print(f"=== 方案 B: Tiktoken BPE (工业标准) ===")
print(f"字典大小 (Vocab Size): {enc.n_vocab} (约10万个常用词片段)")
encoded_bpe = enc.encode(code)
print(f"编码后长度 (Sequence Length): {len(encoded_bpe)}")
print(f"前10个Token: {encoded_bpe[:10]}")

# 反解看看 BPE 到底切分成了什么
print("\n[BPE 切分演示]:")
for idx in encoded_bpe[:10]:
    print(f"{idx} -> '{enc.decode([idx])}'")

print("-" * 40)
print(f"效率提升: {len(encoded_char) / len(encoded_bpe):.2f}x")
print("这意味着同样的上下文窗口(Block Size)，BPE 能读入的信息量是字符级的 3-4 倍！")