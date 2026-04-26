import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-f3bd42dcf379409ba6c9819097637345", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def filter_data(input_file, output_file, mode="sft", target=1000):
    with open(input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    filtered = []
    print(f"正在过滤 {input_file}...")
    for item in samples:
        # 强化 Prompt 指令，确保模型理解 JSON 模式
        instruction = "仅返回 JSON 格式，包含字段 'score' (0-10)。"
        q = f"{instruction} 评分样本: {item}" if mode == "sft" else f"{instruction} 对比并给 chosen 打分(0-1): {item}"
        
        try:
            res = client.chat.completions.create(
                model="qwen-max",
                messages=[{"role": "user", "content": q}],
                response_format={"type": "json_object"}  # 强制 JSON 模式
            )
            content = json.loads(res.choices[0].message.content)
            score = float(content.get("score", 0))
            
            # 记录成功过滤的样本
            if (mode == "sft" and score >= 7.5) or (mode == "pref" and score >= 0.8):
                filtered.append(item)
                print(f"成功保存样本，当前总数: {len(filtered)}")
            
            if len(filtered) >= target: break
        except Exception as e:
            print(f"过滤单条样本时出错: {e}") # 关键：必须打印错误原因
            continue

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=4)
    print(f"保存至 {output_file} 完成。")

if __name__ == "__main__":
    filter_data("raw_sft_data.json", "filtered_sft_data.json", mode="sft")
    filter_data("raw_pref_data.json", "filtered_pref_data.json", mode="pref")