import json
import torch
import os
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, DPOTrainer, SFTConfig, DPOConfig
from openai import OpenAI

# ==========================================
# 0. 阿里云百炼 API 配置 (用于 Q2.2 LLM Judge)
# ==========================================
client = OpenAI(
    api_key="sk-f3bd42dcf379409ba6c9819097637345", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def run_post_training_and_eval():
    # 官方指定模型：Qwen-2.5-0.5B [cite: 54]
    model_id = "Qwen/Qwen2.5-0.5B" 
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" 

    # ==========================================
    # 1. 监督微调 SFT (Q2.1) 
    # ==========================================
    with open("filtered_sft_data.json", "r", encoding="utf-8") as f:
        sft_ds = Dataset.from_list(json.load(f))

    # 优化配置：增加稳定性和收敛精度 [cite: 55, 62]
    sft_config = SFTConfig(
        output_dir="./sft_final_model",
        max_steps=100,               # 适当增加步数以确立知识架构
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4, # 实际 batch size = 8，大幅提升训练平稳度
        learning_rate=5e-5,          # 略微调高学习率配合 Warmup
        lr_scheduler_type="cosine",   # 余弦退火防止后期震荡
        warmup_ratio=0.1,             # 前 10% 步数预热
        dataset_text_field="instruction",
        logging_steps=10,
        bf16=False,                  # 适配硬件限制
        fp16=True if torch.cuda.is_available() else False,
        report_to="none"
    )

    sft_trainer = SFTTrainer(
        model=model_id,
        train_dataset=sft_ds,
        args=sft_config,
        processing_class=tokenizer   
    )

    print("--- 启动 SFT 训练：强化知识对齐 (Q2.1) ---")
    sft_trainer.train()
    sft_trainer.save_model("./sft_final_checkpoint")

    # ==========================================
    # 2. 偏好调优 DPO (Q2.1) 
    # ==========================================
    with open("filtered_pref_data.json", "r", encoding="utf-8") as f:
        pref_ds = Dataset.from_list(json.load(f))
    
    # 优化 DPO：专注于消除机械重复 [cite: 55, 63]
    dpo_config = DPOConfig(
        output_dir="./dpo_final_model",
        max_steps=50,                # DPO 步数增加以纠正逻辑错误
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8, 
        learning_rate=1e-6,          # DPO 需要极小的学习率防止模型变傻
        beta=0.1,                    
        lr_scheduler_type="constant", # DPO 使用恒定学习率有助于微小对齐
        bf16=False,
        fp16=True if torch.cuda.is_available() else False,
        report_to="none"
    )

    dpo_trainer = DPOTrainer(
        model="./sft_final_checkpoint", # 使用 SFT 后的权重 [cite: 53]
        args=dpo_config,
        train_dataset=pref_ds,
        processing_class=tokenizer    
    )

    print("--- 启动 DPO 训练：消除重复与幻觉 (Q2.1) ---")
    dpo_trainer.train()
    dpo_trainer.save_model("./dpo_final_checkpoint")

    # ==========================================
    # 3. LLM-as-a-Judge 评估 (Q2.2) [cite: 56]
    # ==========================================
    test_cases = [
        "请从线性变换的角度，详细解释矩阵特征值的几何意义。",
        "求解一阶线性非齐次微分方程的步骤是什么？请列出公式。",
        "分析快速排序的时间复杂度，并说明最坏情况如何发生。",
        "热力学第二定律如何定义孤立系统的自发熵增？",
        "在 Python 中，DFS 和 BFS 适用于哪些不同的搜索场景？"
    ] 
    
    print("\n--- 启动 LLM-as-a-Judge 评估流程 (Q2.2) ---")
    final_model = AutoModelForCausalLM.from_pretrained("./dpo_final_checkpoint", device_map="auto")
    
    evaluation_log = []

    for q in test_cases:
        # 使用模板引导：防止模型陷入无限循环重复模式
        messages = [
            {"role": "system", "content": "你是一位耐心、专业的大学教授。请条理清晰地回答学生的问题，禁止重复冗余内容。"},
            {"role": "user", "content": q}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(final_model.device)
        
        with torch.no_grad():
            # 引入 repetition_penalty：物理层面强制抑制机械重复
            out = final_model.generate(
                **inputs, 
                max_new_tokens=250, 
                repetition_penalty=1.2, 
                temperature=0.7,
                top_p=0.9
            )
        generated_text = tokenizer.decode(out[0], skip_special_tokens=True).split("assistant\n")[-1]
        
        # 调用强力模型 qwen-max 进行打分评估 [cite: 58]
        try:
            judge_response = client.chat.completions.create(
                model="qwen-max", 
                messages=[
                    {"role": "system", "content": "你是一位资深的大学教授。"},
                    {"role": "user", "content": f"问题: {q}\n模型回答: {generated_text}\n请根据准确性和逻辑性对回答评分 (1-5) 并给出评价。"}
                ]
            )
            feedback = judge_response.choices[0].message.content
            print(f"\n[用例]: {q}\n[评分评价]: {feedback}")
            evaluation_log.append({"question": q, "response": generated_text, "judge_feedback": feedback})
        except Exception as e:
            print(f"Judge API 失败: {e}")

    with open("evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_log, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    run_post_training_and_eval()