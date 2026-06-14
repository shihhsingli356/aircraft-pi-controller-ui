import os
import json
import math

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import control as ct

from plant_evaluator import evaluate, build_pi_closed_loop


# ============================================================
# 基础配置
# ============================================================
st.set_page_config(
    page_title="Aircraft PI Controller Tuning",
    page_icon="✈️",
    layout="wide"
)

HISTORY_FILE = "tuning_history.json"
STEP_IMAGE = "step_response_best.png"
CONVERGENCE_IMAGE = "tuning_convergence.png"


# ============================================================
# 页面美化 CSS
# ============================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(135deg, #102a43 0%, #1d4ed8 55%, #60a5fa 100%);
        padding: 30px 36px;
        border-radius: 20px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
    }

    .hero h1 {
        margin: 0;
        font-size: 36px;
        font-weight: 800;
    }

    .hero p {
        margin-top: 10px;
        font-size: 16px;
        opacity: 0.95;
    }

    .card {
        background-color: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        margin-bottom: 16px;
    }

    .card-title {
        font-size: 18px;
        font-weight: 750;
        color: #111827;
        margin-bottom: 8px;
    }

    .card-text {
        font-size: 14px;
        color: #4b5563;
        line-height: 1.7;
    }

    .pass-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background-color: #dcfce7;
        color: #166534;
        font-weight: 800;
        border: 1px solid #86efac;
    }

    .fail-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background-color: #fee2e2;
        color: #991b1b;
        font-weight: 800;
        border: 1px solid #fecaca;
    }

    .warn-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background-color: #fef3c7;
        color: #92400e;
        font-weight: 800;
        border: 1px solid #fde68a;
    }

    div[data-testid="stMetricValue"] {
        font-size: 26px;
        font-weight: 850;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #4b5563;
    }

    .footer {
        text-align: center;
        color: #6b7280;
        font-size: 13px;
        padding-top: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 工具函数
# ============================================================
def load_tuning_history(filepath: str = HISTORY_FILE):
    """读取小组成员已经生成的 Agent 调参历史"""
    if not os.path.exists(filepath):
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        history = json.load(f)

    return history


def history_to_dataframe(history):
    """将 tuning_history.json 转换为前端表格"""
    rows = []

    for i, item in enumerate(history, start=1):
        all_met = bool(item.get("all_met", False))
        failed_specs = item.get("failed_specs", [])

        rows.append({
            "Iteration": i,
            "Kp": item.get("Kp"),
            "Ki": item.get("Ki"),
            "Rise Time (s)": item.get("rise_time"),
            "Overshoot (%)": item.get("overshoot"),
            "Settling Time (s)": item.get("settling_time"),
            "ess_accel": item.get("ess_accel"),
            "Status": "Pass" if all_met else "Fail",
            "Failed Specs": "None" if not failed_specs else ", ".join(failed_specs)
        })

    return pd.DataFrame(rows)


def get_final_result(history):
    """
    获取最终展示结果。
    优先选择第一个 all_met=True 的结果；
    如果没有达标结果，就取最后一轮。
    """
    if not history:
        return None

    for item in history:
        if item.get("all_met", False):
            return item

    return history[-1]


def safe_value(value, digits=6):
    """安全格式化数值"""
    try:
        v = float(value)
        if math.isinf(v):
            return "inf"
        return f"{v:.{digits}f}"
    except Exception:
        return str(value)


def draw_real_step_response(kp: float, ki: float):
    """根据 plant_evaluator.py 中的真实闭环模型绘制阶跃响应"""
    _, closed_loop = build_pi_closed_loop(kp, ki)
    t, y = ct.step_response(closed_loop)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(t, y, linewidth=2.2, label="PI Controlled Response")
    ax.axhline(1.0, linestyle="--", linewidth=1.2, label="Reference")
    ax.axhline(1.02, linestyle=":", linewidth=1.2, label="+2% Band")
    ax.axhline(0.98, linestyle=":", linewidth=1.2, label="-2% Band")

    ax.set_title(f"Step Response  (Kp={kp:.4f}, Ki={ki:.4f})", fontsize=13)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Output")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()

    return fig


def show_status_badge(is_pass: bool):
    """显示达标状态"""
    if is_pass:
        st.markdown(
            '<span class="pass-badge">✅ 满足全部性能指标 Pass</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<span class="fail-badge">❌ 未满足全部性能指标 Fail</span>',
            unsafe_allow_html=True
        )


def show_file_status():
    """显示关键文件是否存在"""
    files = {
        "plant_evaluator.py": os.path.exists("plant_evaluator.py"),
        "tuning_history.json": os.path.exists(HISTORY_FILE),
        "step_response_best.png": os.path.exists(STEP_IMAGE),
        "tuning_convergence.png": os.path.exists(CONVERGENCE_IMAGE),
    }

    for filename, exists in files.items():
        if exists:
            st.success(f"{filename} 已找到")
        else:
            st.warning(f"{filename} 未找到")


# ============================================================
# 顶部标题
# ============================================================
st.markdown(
    """
    <div class="hero">
        <h1>✈️ LLM Agent for PI Controller Tuning</h1>
        <p>
        Aircraft Attitude Control System · 子问题B：基于时域指标的 PI 控制器自动整定前端界面
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 读取历史数据
# ============================================================
history = load_tuning_history()
history_df = history_to_dataframe(history) if history else pd.DataFrame()
final_result = get_final_result(history)


# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.header("⚙️ 控制面板")

    st.markdown("### 文件状态")
    show_file_status()

    st.divider()

    st.markdown("### 手动测试参数")

    default_kp = 11.8
    default_ki = 0.5

    if final_result:
        default_kp = float(final_result.get("Kp", 11.8))
        default_ki = float(final_result.get("Ki", 0.5))

    manual_kp = st.number_input(
        "Kp",
        value=default_kp,
        step=0.1,
        format="%.4f"
    )

    manual_ki = st.number_input(
        "Ki",
        value=default_ki,
        step=0.05,
        format="%.4f"
    )

    st.divider()

    st.markdown("### 子问题B性能指标")
    st.info(
        "PI Controller: Gc(s)=Kp+Ki/s\n\n"
        "- ess_accel ≤ 0.2\n"
        "- Overshoot ≤ 5%\n"
        "- Rise Time ≤ 0.01 s\n"
        "- Settling Time ≤ 0.02 s"
    )

    if st.button("重置界面", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# ============================================================
# 首页概览卡片
# ============================================================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">控制任务</div>
            <div class="card-text">
            本界面用于展示 LLM Agent 对飞机姿态控制系统 PI 控制器参数 Kp、Ki 的自动整定过程。
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">前端功能</div>
            <div class="card-text">
            显示调参历史、最终参数、性能指标、阶跃响应曲线，并支持手动输入 Kp、Ki 进行测试。
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">数据来源</div>
            <div class="card-text">
            Agent 调参历史来自 tuning_history.json；手动测试调用 plant_evaluator.py 中的真实模型。
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Tabs 主体
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(
    ["🏁 最终结果", "🤖 Agent调参过程", "🧪 手动参数测试", "📁 文件与说明"]
)


# ============================================================
# Tab 1：最终结果
# ============================================================
with tab1:
    st.subheader("最终 PI 控制器整定结果")

    if not final_result:
        st.error("未读取到 tuning_history.json，请确认该文件和 app.py 放在同一文件夹下。")
    else:
        kp = float(final_result["Kp"])
        ki = float(final_result["Ki"])

        st.markdown("### 最优控制器参数")
        st.latex(r"G_c(s)=K_p+\frac{K_i}{s}")
        st.latex(fr"G_c(s)={kp:.4f}+\frac{{{ki:.4f}}}{{s}}")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Final Kp", f"{kp:.4f}")
        m2.metric("Final Ki", f"{ki:.4f}")
        m3.metric("Rise Time", f'{final_result["rise_time"]:.6f} s')
        m4.metric("Overshoot", f'{final_result["overshoot"]:.4f}%')
        m5.metric("Settling Time", f'{final_result["settling_time"]:.6f} s')
        m6.metric("ess_accel", f'{final_result["ess_accel"]:.6f}')

        show_status_badge(bool(final_result.get("all_met", False)))

        st.divider()

        left, right = st.columns([1, 1])

        with left:
            st.markdown("### 真实模型生成的最终阶跃响应")
            fig = draw_real_step_response(kp, ki)
            st.pyplot(fig, use_container_width=True)

        with right:
            st.markdown("### 小组成员保存的最终阶跃响应图")
            if os.path.exists(STEP_IMAGE):
                st.image(STEP_IMAGE, caption="step_response_best.png", use_container_width=True)
            else:
                st.warning("未找到 step_response_best.png。当前已使用真实模型重新绘制左侧曲线。")


# ============================================================
# Tab 2：Agent 调参过程
# ============================================================
with tab2:
    st.subheader("LLM Agent 调参历史展示")

    st.write(
        "这里展示小组成员已经完成的 Agent 调参过程。前端读取 `tuning_history.json`，"
        "显示每一轮的 Kp、Ki 和性能指标。"
    )

    if not history:
        st.error("未找到或未成功读取 tuning_history.json。")
    else:
        col_a, col_b = st.columns([1, 2])

        with col_a:
            st.metric("有效迭代次数", len(history))
            if final_result:
                st.metric("最终 Kp", final_result["Kp"])
                st.metric("最终 Ki", final_result["Ki"])

        with col_b:
            if final_result and final_result.get("all_met", False):
                st.success("Agent 已找到满足全部指标的 PI 控制器参数。")
            else:
                st.warning("Agent 历史中未找到全部达标的参数，请检查 tuning_history.json。")

        st.markdown("### 调参历史表")
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        st.markdown("### 收敛过程可视化")

        if os.path.exists(CONVERGENCE_IMAGE):
            st.image(
                CONVERGENCE_IMAGE,
                caption="tuning_convergence.png：Kp/Ki 与性能指标随迭代变化",
                use_container_width=True
            )
        else:
            st.warning("未找到 tuning_convergence.png。下面使用表格数据绘制简化版收敛图。")

            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            iterations = list(range(1, len(history) + 1))

            kp_values = [x["Kp"] for x in history]
            ki_values = [x["Ki"] for x in history]
            rise_values = [x["rise_time"] for x in history]
            overshoot_values = [x["overshoot"] for x in history]
            settling_values = [x["settling_time"] for x in history]
            ess_values = [x["ess_accel"] for x in history]

            axes[0, 0].plot(iterations, kp_values, marker="o", label="Kp")
            axes[0, 0].plot(iterations, ki_values, marker="s", label="Ki")
            axes[0, 0].set_title("Kp and Ki")
            axes[0, 0].set_xlabel("Iteration")
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].legend()

            axes[0, 1].plot(iterations, rise_values, marker="o")
            axes[0, 1].axhline(0.01, linestyle="--", label="Spec ≤ 0.01s")
            axes[0, 1].set_title("Rise Time")
            axes[0, 1].set_xlabel("Iteration")
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].legend()

            axes[1, 0].plot(iterations, overshoot_values, marker="o")
            axes[1, 0].axhline(5.0, linestyle="--", label="Spec ≤ 5%")
            axes[1, 0].set_title("Overshoot")
            axes[1, 0].set_xlabel("Iteration")
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].legend()

            axes[1, 1].plot(iterations, settling_values, marker="o", label="Settling Time")
            axes[1, 1].plot(iterations, ess_values, marker="s", label="ess_accel")
            axes[1, 1].axhline(0.02, linestyle="--", label="ts Spec ≤ 0.02s")
            axes[1, 1].axhline(0.2, linestyle=":", label="ess Spec ≤ 0.2")
            axes[1, 1].set_title("Settling Time and ess_accel")
            axes[1, 1].set_xlabel("Iteration")
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].legend()

            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)


# ============================================================
# Tab 3：手动参数测试
# ============================================================
with tab3:
    st.subheader("手动输入 Kp、Ki 测试")

    st.write(
        "该功能用于验证任意一组 PI 参数的控制性能。"
        "输入参数后，前端会调用 `plant_evaluator.evaluate(Kp, Ki)` 进行真实模型评估。"
    )

    run_manual = st.button("运行手动测试", type="primary", use_container_width=True)

    if run_manual:
        try:
            result = evaluate(float(manual_kp), float(manual_ki))

            st.markdown("### 手动测试结果")

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Kp", f'{result["Kp"]:.4f}')
            c2.metric("Ki", f'{result["Ki"]:.4f}')
            c3.metric("Rise Time", f'{result["rise_time"]:.6f} s')
            c4.metric("Overshoot", f'{result["overshoot"]:.4f}%')
            c5.metric("Settling Time", f'{result["settling_time"]:.6f} s')
            c6.metric("ess_accel", f'{result["ess_accel"]:.6f}')

            show_status_badge(bool(result.get("all_met", False)))

            if not result.get("all_met", False):
                failed = result.get("failed_specs", [])
                if failed:
                    st.warning("未满足的指标：" + "，".join(failed))

            st.markdown("### 当前参数对应的阶跃响应曲线")
            fig = draw_real_step_response(float(manual_kp), float(manual_ki))
            st.pyplot(fig, use_container_width=True)

        except Exception as e:
            st.error("手动测试运行失败，请检查 plant_evaluator.py 和依赖库是否正常。")
            st.exception(e)

    else:
        st.info("在左侧输入 Kp、Ki 后，点击“运行手动测试”。默认参数为小组成员得到的最终参数。")


# ============================================================
# Tab 4：文件与说明
# ============================================================
with tab4:
    st.subheader("前端对接说明")

    st.markdown(
        """
        当前前端使用方式：

        1. `tuning_history.json`：读取小组成员已经完成的 LLM Agent 调参历史；
        2. `plant_evaluator.py`：调用真实控制系统模型，完成手动参数测试；
        3. `step_response_best.png`：展示小组成员保存的最优阶跃响应图；
        4. `tuning_convergence.png`：展示小组成员保存的调参收敛图。

        当前版本**不直接调用 DeepSeek API**，这样运行更稳定，也避免前端展示时因为网络或 API Key 出错。
        """
    )

    st.markdown("### 前端文件内容展示")

    st.code(
        """
aircraft_pi_frontend/
├── app.py
├── plant_evaluator.py
├── tuning_history.json
├── step_response_best.png
├── tuning_convergence.png
└── requirements.txt
        """,
        language="text"
    )

    st.markdown("### 运行命令")

    st.code(
        """
streamlit run app.py
        """,
        language="powershell"
    )

    st.markdown("### 依赖安装")

    st.code(
        """
pip install -r requirements.txt
pip install streamlit pandas
        """,
        language="powershell"
    )

    st.markdown("### 当前检测到的关键文件")

    file_status_df = pd.DataFrame([
        {"File": "plant_evaluator.py", "Exists": os.path.exists("plant_evaluator.py")},
        {"File": "tuning_history.json", "Exists": os.path.exists(HISTORY_FILE)},
        {"File": "step_response_best.png", "Exists": os.path.exists(STEP_IMAGE)},
        {"File": "tuning_convergence.png", "Exists": os.path.exists(CONVERGENCE_IMAGE)},
        {"File": "requirements.txt", "Exists": os.path.exists("requirements.txt")},
    ])

    st.dataframe(file_status_df, use_container_width=True, hide_index=True)


# ============================================================
# 页脚
# ============================================================
st.markdown(
    """
    <div class="footer">
        Aircraft Attitude Control System · PI Controller Tuning Interface · Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True
)