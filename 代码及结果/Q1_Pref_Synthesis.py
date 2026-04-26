import json
import random
from openai import OpenAI

client = OpenAI(
    api_key="sk-f3bd42dcf379409ba6c9819097637345", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def generate_pref_data(target_count=2000):
    all_pref = []
    subjects = ["线性代数", "微积分", "数据结构", "量子物理"]
    print(f"开始生成 DPO 偏好数据...")

    try:
        while len(all_pref) < target_count:
            sub = random.choice(subjects)
            prompt = f"作为{sub}教授，针对同一问题生成10组偏好对。包含prompt, chosen(详细引导), rejected(生硬给答案)。JSON: {{'preferences': [...]}}"
            try:
                completion = client.chat.completions.create(
                    model="qwen-plus",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}
                )
                batch = json.loads(completion.choices[0].message.content)
                prefs = batch.get("preferences", [])
                all_pref.extend(prefs)
                print(f"偏好对进度: {len(all_pref)}/{target_count}")
                with open("raw_pref_data_tmp.json", "w", encoding="utf-8") as tmp_f:
                    json.dump(all_pref, tmp_f, ensure_ascii=False)
            except Exception as e:
                print(f"生成中断: {e}")
                break
    finally:
        if all_pref:
            with open("raw_pref_data.json", "w", encoding="utf-8") as f:
                json.dump(all_pref[:target_count], f, ensure_ascii=False, indent=4)
            print(f"成功保存 {len(all_pref)} 条偏好对到 raw_pref_data.json") [cite: 2]

if __name__ == "__main__":
    generate_pref_data(2000)