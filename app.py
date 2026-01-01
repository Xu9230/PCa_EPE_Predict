import streamlit as st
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

# Streamlit 页面标题
st.title("前列腺 EPE 风险预测工具（Integrated MRI-Clinical score）")

st.write("注意：神经血管束增粗与包膜中断为二分类变量，0=否，1=是\n")

# 用户输入
age = st.number_input("Age (y)：", min_value=30, max_value=100, value=70)
fpsa = st.number_input("fPSA (ng/ml)：", min_value=0.0, value=4.0)
ftpsa = st.number_input("f/tPSA：", min_value=0.0, max_value=1.0, value=0.18)
lcc = st.number_input("LCC (mm)：", min_value=0.0, value=28.0)
neuro = st.selectbox("神经血管束增粗 (0/1)：", [0, 1])
capsular = st.selectbox("包膜中断 (0/1)：", [0, 1])

# 预测按钮
if st.button("预测"):
    try:
        # Z-score 计算
        age_z = (age - mean_std["Age"][0]) / mean_std["Age"][1]
        fpsa_z = (fpsa - mean_std["fPSA"][0]) / mean_std["fPSA"][1]
        ftpsa_z = (ftpsa - mean_std["f/tPSA"][0]) / mean_std["f/tPSA"][1]
        lcc_z = (lcc - mean_std["LCC"][0]) / mean_std["LCC"][1]

        # Logit 计算
        logit = (coef["Intercept"] +
                 coef["fPSA"] * fpsa_z +
                 coef["f/tPSA"] * ftpsa_z +
                 coef["LCC"] * lcc_z +
                 coef["Age"] * age_z +
                 coef["Neurovascular"] * neuro +
                 coef["Capsular_loss"] * capsular)

        # 转化为概率
        prob = 1 / (1 + math.exp(-logit))

        # 输出结果
        st.write(f"预测概率：EPE = {prob*100:.2f}%")
        result = "EPE" if prob >= cutoff else "非EPE"
        st.write(f"预测结果：{result}")

    except Exception as e:
        st.error("计算出错，请检查输入值是否正确。")
        st.error(e)
