"""
plant_evaluator.py
==================
飞机姿态控制系统 — 被控对象建模 & PI控制器性能评估函数

基于 taskA (1).m 的标称系统参数，用 Python control 库复现。
提供 evaluate(Kp, Ki) 接口供 LLM Agent 调用。

子问题(b) PI控制器，时域规格：
  - 加速度输入稳态误差 ≤ 0.2
  - 最大超调量 ≤ 5%
  - 上升时间 tr ≤ 0.01 sec
  - 调节时间 ts ≤ 0.02 sec
"""

import numpy as np
import control as ct


# ============================================================
#  标称系统参数 (与 MATLAB 代码完全一致)
# ============================================================
K_s = 1.0        # 编码器增益 [V/rad]
K   = 181.17     # 前置放大器增益 (关键参数!)
K1  = 10.0       # 功率放大器增益 [A/V]
K2  = 0.5        # 电流反馈增益 [V/A]
K_t = 0.0        # 测速反馈增益 [V/(rad/s)]
Ra  = 5.0        # 电枢电阻 [Ω]
La  = 0.003      # 电枢电感 [H]
Ki_motor = 9.0   # 电机转矩常数 [N·m/A]
Kb  = 0.0636     # 反电动势常数 [V/(rad/s)]
Jm  = 0.0001     # 电机转子转动惯量 [kg·m²]
JL  = 0.01       # 负载转动惯量 [kg·m²]
Bm  = 0.005      # 电机粘性摩擦系数 [N·m·s]
BL  = 1.0        # 负载粘性摩擦系数 [N·m·s]
N   = 1.0 / 10.0 # 齿轮减速比 (电机:负载 = 1:10)

# 折算到电机轴的总惯量与总粘性摩擦系数
Jt = Jm + N**2 * JL
Bt = Bm + N**2 * BL

# ============================================================
#  标称系统传递函数 (不含控制器)
#  参考 MATLAB:
#    G_system = (1/s) * (K_s*K*K1*Ki*N) /
#              ((Ra+La*s)*(Jt*s+Bt) + (Kb*Ki + K1*K2*(Jt*s+Bt) + K*K1*Ki*K_t))
#  当 K_t=0 时, 分母不含控制器增益 K
# ============================================================

# 分母多项式: (Ra + La*s)*(Jt*s + Bt) + Kb*Ki_motor + K1*K2*(Jt*s + Bt) + K*K1*Ki_motor*K_t
# 当 K_t=0 时:
# = La*Jt*s^2 + (La*Bt + Ra*Jt + K1*K2*Jt)*s + (Ra*Bt + Kb*Ki_motor + K1*K2*Bt)
den_coeffs = [
    La * Jt,                                    # s^2 系数
    La * Bt + Ra * Jt + K1 * K2 * Jt,           # s^1 系数
    Ra * Bt + Kb * Ki_motor + K1 * K2 * Bt      # s^0 系数
]

# 分子 (不含 1/s, 不含控制器): K_s * K1 * Ki_motor * N
# PI控制器替换了前置放大器 K=181.17，因此分子中不含 K
num_gain = K_s * K1 * Ki_motor * N

# 不含积分器与控制器的基础传递函数
G_base = ct.tf([num_gain], den_coeffs)

# 积分器 1/s
integrator = ct.tf([1], [1, 0])


def build_pi_closed_loop(Kp: float, Ki: float):
    """
    根据 PI 控制器参数构建闭环系统。

    开环: G_ol = (Kp + Ki/s) * (1/s) * G_base
          = (Kp*s + Ki) / s^2 * G_base
    闭环 (单位反馈): T = G_ol / (1 + G_ol)
    """
    # PI 控制器: Gc(s) = Kp + Ki/s = (Kp*s + Ki) / s
    Gc = ct.tf([Kp, Ki], [1, 0])

    # 开环传递函数
    G_ol = ct.series(Gc, integrator, G_base)

    # 闭环传递函数 (单位负反馈)
    T = ct.feedback(G_ol, 1)

    return G_ol, T


def compute_ess_accel(Ki: float) -> float:
    """
    计算加速度输入 (1/2 * t^2) 下的稳态误差。

    使用终值定理:
      ess = 1 / Ka,  Ka = lim(s→0) s^2 * G_ol(s)

    G_ol(s) = (Kp*s + Ki) * num_gain / (s^2 * den(s))
    其中 den(s) = La*Jt*s^2 + (La*Bt+Ra*Jt+K1*K2*Jt)*s + (Ra*Bt+Kb*Ki_orig+K1*K2*Bt)

    Ka = Ki * num_gain / den(0)
       = Ki * (K_s * K1 * Ki_orig * N) / (Ra*Bt + Kb*Ki_orig + K1*K2*Bt)
    """
    Ka = Ki * num_gain / den_coeffs[2]  # den_coeffs[2] is the constant term
    if Ka == 0:
        return float('inf')
    return 1.0 / Ka


def evaluate(Kp: float, Ki: float, verbose: bool = False):
    """
    评估给定 PI 参数的性能。

    Parameters
    ----------
    Kp : float  — 比例增益
    Ki : float  — 积分增益
    verbose : bool — 是否打印详细信息

    Returns
    -------
    dict:
        "Kp"              : Kp,
        "Ki"              : Ki,
        "rise_time"        : 上升时间 [s] (10%→90%),
        "overshoot"        : 超调量 [%],
        "settling_time"    : 调节时间 [s] (2% 准则),
        "ess_step"         : 单位阶跃稳态误差,
        "ess_accel"        : 加速度输入稳态误差,
        "all_met"          : 是否全部达标,
        "failed_specs"     : 未达标的指标列表,
    """
    result = {"Kp": Kp, "Ki": Ki}

    # ---- 稳定性检查 ----
    try:
        G_ol, T = build_pi_closed_loop(Kp, Ki)
    except Exception:
        result["rise_time"]     = float("inf")
        result["overshoot"]     = float("inf")
        result["settling_time"] = float("inf")
        result["ess_step"]      = float("inf")
        result["ess_accel"]     = compute_ess_accel(Ki)
        result["all_met"]       = False
        result["failed_specs"]  = ["SYSTEM_UNSTABLE"]
        return result

    poles = ct.poles(T)
    if np.any(np.real(poles) >= 0):
        result["rise_time"]     = float("inf")
        result["overshoot"]     = float("inf")
        result["settling_time"] = float("inf")
        result["ess_step"]      = float("inf")
        result["ess_accel"]     = compute_ess_accel(Ki)
        result["all_met"]       = False
        result["failed_specs"]  = ["SYSTEM_UNSTABLE"]
        return result

    # ---- 阶跃响应 ----
    t, y = ct.step_response(T)
    yss = y[-1]

    # 超调量
    ymax = np.max(y)
    overshoot = 100.0 * (ymax - yss) / yss if yss > 0 else float("inf")

    # 调节时间 (2% 准则)
    lower = 0.98 * yss
    upper = 1.02 * yss
    idx_settle = np.where((y > upper) | (y < lower))[0]
    if len(idx_settle) == 0:
        settling_time = 0.0
    else:
        settling_time = t[idx_settle[-1]]

    # 上升时间 (10% → 90%)
    y10 = 0.10 * yss
    y90 = 0.90 * yss
    idx10 = np.where(y >= y10)[0]
    idx90 = np.where(y >= y90)[0]
    if len(idx10) > 0 and len(idx90) > 0:
        rise_time = t[idx90[0]] - t[idx10[0]]
    else:
        rise_time = float("inf")

    # 阶跃稳态误差 (期望值为 1)
    ess_step = 1.0 - yss

    # 加速度稳态误差
    ess_accel = compute_ess_accel(Ki)

    # ---- 组装结果 (转为 float, 处理 inf 值) ----
    def safe_round(val, ndigits=6):
        try:
            f = float(val)
            if np.isinf(f):
                return f  # 保留 inf, 不 round
            return round(f, ndigits)
        except (TypeError, ValueError):
            return float(val)

    result["rise_time"]     = safe_round(rise_time, 6)
    result["overshoot"]     = safe_round(overshoot, 4)
    result["settling_time"] = safe_round(settling_time, 6)
    result["ess_step"]      = safe_round(ess_step, 6)
    result["ess_accel"]     = safe_round(ess_accel, 6)

    # ---- 检查规格 ----
    failed = []
    specs = {
        "ess_accel ≤ 0.2":       ess_accel <= 0.2,
        "overshoot ≤ 5%":        overshoot <= 5.0,
        "rise_time ≤ 0.01 s":    rise_time <= 0.01,
        "settling_time ≤ 0.02 s": settling_time <= 0.02,
    }
    for desc, met in specs.items():
        if not met:
            failed.append(desc)

    result["all_met"]      = len(failed) == 0
    result["failed_specs"] = failed

    if verbose:
        print(f"\n  Kp={Kp:.4f}, Ki={Ki:.4f}")
        ok = "OK" if specs['rise_time ≤ 0.01 s'] else "FAIL"
        print(f"  rise_time:      {rise_time:.6f} s  [{ok}]")
        ok = "OK" if specs['overshoot ≤ 5%'] else "FAIL"
        print(f"  overshoot:      {overshoot:.4f} %  [{ok}]")
        ok = "OK" if specs['settling_time ≤ 0.02 s'] else "FAIL"
        print(f"  settling_time:  {settling_time:.6f} s  [{ok}]")
        print(f"  ess_step:       {ess_step:.6f}")
        ok = "OK" if specs['ess_accel ≤ 0.2'] else "FAIL"
        print(f"  ess_accel:      {ess_accel:.6f}    [{ok}]")
        print(f"  all_met:        {result['all_met']}")

    return result


# ============================================================
#  自测
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print(" Attitude Control System - PI Evaluator")
    print("=" * 60)
    print(f"  Jt = {Jt:.6f} kg*m^2")
    print(f"  Bt = {Bt:.6f} N*m*s")
    print(f"  G_base = {G_base}")
    print(f"  Ki min for ess_accel <= 0.2: {den_coeffs[2] / (num_gain * 0.2):.4f}")
    print()

    # 快速测试几组参数
    for Kp, Ki in [(500, 100), (1000, 500), (2000, 1000)]:
        evaluate(Kp, Ki, verbose=True)