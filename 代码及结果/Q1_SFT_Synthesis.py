import json
import random
import time
from openai import OpenAI

client = OpenAI(
    api_key="sk-f3bd42dcf379409ba6c9819097637345", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def generate_sft_data(target_count=2000):
    all_sft = []
    subjects = ["线性代数", "微积分", "数据结构", "量子物理"]
    print(f"开始生成 SFT 数据...")

    try:
        while len(all_sft) < target_count:
            sub = random.choice(subjects)
            prompt = f"作为{sub}教授，生成10个SFT样本(instruction/response)。严格JSON格式: {{'samples': [...]}}"
            try:
                completion = client.chat.completions.create(
                    model="qwen-plus",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}
                )
                batch = json.loads(completion.choices[0].message.content)
                samples = batch.get("samples", [])
                all_sft.extend(samples)
                print(f"已生成: {len(all_sft)}/{target_count}")
                # 实时保存，防止崩溃丢失 [cite: 2]
                with open("raw_sft_data_tmp.json", "w", encoding="utf-8") as tmp_f:
                    json.dump(all_sft, tmp_f, ensure_ascii=False)
            except Exception as e:
                print(f"当前批次生成错误: {e}")
                break # 遇错停止，进入 finally 保存
    finally:
        if all_sft:
            with open("raw_sft_data.json", "w", encoding="utf-8") as f:
                json.dump(all_sft[:target_count], f, ensure_ascii=False, indent=4)
            print(f"成功保存 {len(all_sft)} 条数据到 raw_sft_data.json") [cite: 2]

if __name__ == "__main__":
    generate_sft_data(2000)