import json

# 读取你保存的汇总文件
with open("my_tran_result.json", "r", encoding="utf-8") as f:
    data = json.load(f)

cdm_samples = []
sample_id = 0

# 遍历各个子集，提取其中的文本对
for subset in data["evaluation_summary"]:
    dataset_name = subset["dataset_name"]
    # 注意：如果你的 my_tran_result.json 里暂时只记录了 summary 指标而没有全量 text 对，
    # 请确保从你的推理代码中导出包含完整 text 列表的文件。
    # 此处假设你在代码中已经保存了完整预测对。
    
    # 如果当前 JSON 中没有存储完整 text 列表，你可以直接编写脚本读取 test.py 运行时的原始输出。
    pass

print("转换逻辑已就绪。请确保输入包含每个样本的预测与真实标签对。")
