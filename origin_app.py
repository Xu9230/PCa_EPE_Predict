import math

# 平均值和标准差（用于计算 Z-score）
mean_std = {
    "Age": (69.897, 6.963),
    "fPSA": (3.936, 6.545),
    "f/tPSA": (0.177, 0.196),
    "LCC": (28.391, 27.357)
}

# Logit 模型系数
coef = {
    "Intercept": -1.297,
    "fPSA": 0.445,
    "f/tPSA": -0.502,
    "LCC": 0.428,
    "Age": 0.181,
    "Neurovascular": 0.641,  # 神经血管束增粗
    "Capsular_loss": 0.962    # 包膜中断
}

# EPE cutoff
cutoff = 0.355

print("EPE 风险预测工具（Integrated MRI-Clinical score）")
print("请输入以下患者信息：")
print("注意：神经血管束增粗与包膜中断为二分类变量，0=否，1=是\n")

try:
    # 交互式输入
    age = float(input("Age (y)："))
    fpsa = float(input("fPSA (ng/ml)："))
    ftpsa = float(input("f/tPSA："))
    lcc = float(input("LCC (mm)："))
    neuro = int(input("神经血管束增粗 (0/1)："))
    capsular = int(input("包膜中断 (0/1)："))

    # 计算 Z-score
    age_z = (age - mean_std["Age"][0]) / mean_std["Age"][1]
    fpsa_z = (fpsa - mean_std["fPSA"][0]) / mean_std["fPSA"][1]
    ftpsa_z = (ftpsa - mean_std["f/tPSA"][0]) / mean_std["f/tPSA"][1]
    lcc_z = (lcc - mean_std["LCC"][0]) / mean_std["LCC"][1]

    # 计算 Logit 值
    logit = (coef["Intercept"] +
             coef["fPSA"] * fpsa_z +
             coef["f/tPSA"] * ftpsa_z +
             coef["LCC"] * lcc_z +
             coef["Age"] * age_z +
             coef["Neurovascular"] * neuro +
             coef["Capsular_loss"] * capsular)

    # 转化为概率
    prob = 1 / (1 + math.exp(-logit))

    # 输出概率
    print(f"\n预测概率：EPE = {prob*100:.2f}%")

    # 根据 cutoff 输出 EPE 或 非EPE
    if prob >= cutoff:
        print("预测结果：EPE")
    else:
        print("预测结果：非EPE")

except Exception as e:
    print("输入有误，请检查数值输入。")
    print(e)
