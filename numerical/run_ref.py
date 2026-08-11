# run_ref.py
# 放在 C:\Users\lsy\Desktop\project\apnn_test\ 目录下

import os
import sys
import numpy as np
from math import pi

# 1. 导入修复后的求解器（现在文件夹已改名为 bgk，可以正常导入了）
from bgk.bgk_solver import BGKSolver
from bgk.utils import Maxwellian  # 刚创建的 utils.py 里的函数

# 2. 定义初始条件生成函数（用于构造激波管左右状态）
def func0(x, func_l, func_r):
    return func_l + (func_r - func_l) * 0.5 * (np.tanh(20.0 * x) + 1.0)

# 3. 手动构造配置对象（替代缺失的 JSON 文件）
class DomainConfig:
    pass

# 设置计算域参数（匹配你之前报错路径中的 kn=1e0 场景）
cfg = DomainConfig()
cfg.xmin, cfg.xmax = -0.5, 0.5      # 空间范围
cfg.nx = 100                         # 空间网格数
cfg.vmin, cfg.vmax = -10, 10        # 速度范围
cfg.nv = 32                          # 速度离散点数
cfg.BC_type = "cauchy"              # 边界条件（外推）
cfg.stepper = "IMEX"                # 时间格式

# 4. 物理参数（对应 kn=1e0 的黎曼问题）
kn = 1e0
rho_l, u_l, T_l = 1.5, 0.0, 1.5
rho_r, u_r, T_r = 0.625, 0.0, 0.75

# 5. 实例化求解器并赋初值
solver = BGKSolver(cfg)
solver.set_time_stepper("IMEX")

x, v = solver.x, solver.v
rho0 = func0(x, rho_l, rho_r)
u0 = func0(x, u_l, u_r)
T0 = func0(x, T_l, T_r)
f0 = Maxwellian(v, rho0, u0, T0)
solver.set_initial(kn, f0)

# 6. 时间推进（模拟 0.1 秒，步长 0.001）
t_final, dt = 0.1, 0.001
for step in range(int(t_final // dt)):
    solver.solve(dt, n_iter=1)
    if step % 20 == 0:  # 每 20 步打印一次进度
        print(f"推进中: {step * dt:.3f} / {t_final:.1f} 秒", end="\r")

print("\n模拟完成！正在保存数据...")

# 7. 保存 .npz 文件到你的 data 目录（解决之前的 FileNotFoundError）
save_dir = os.path.join("data")
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, "dirichlet_ref_kn1e0.npz")
np.savez(
    save_path,
    density=solver.get_gas_macro()[0],
    momentum=solver.get_gas_macro()[1],
    energy=solver.get_gas_macro()[2],
)

print(f"✅ 参考解已成功生成: {save_path}")
print(f"文件大小: {os.path.getsize(save_path)} 字节")