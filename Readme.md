# BGK 方程的渐近保持神经网络

## 环境
- PyTorch
- TensorFlow

## 结构
apnn_test/                         # 项目根目录 (上一级)
├── bgk_pytorch                    # bgk的训练
│   ├── bgk_dataset.py             # 神经网络数据采样
│   ├── bgk_solver.py              # 神经网络求解器
│   ├── bgk_example.ipynb          # 训练jupyter
│   └── bgk.yaml                   # 参数配置           
├── model                          # 模型
│   └── bgk_net.py                 # 残差网络
├── numerial                       # bgk的数值求解
│   ├── run_ref.py                 # 运行程序
│   └── bgk
│       ├── bgk_solver.py          # 求解器
│       ├── utils.py               # 求解要用的有用函数
│       └── configs                # 参数
└── equation                       # 神经网络的方程
│   └── bgk_eqn.py                 # 残差        
├── load_yaml.py                    
├── make_dir.py                    
├── Readme.md                      
└── __pycache__