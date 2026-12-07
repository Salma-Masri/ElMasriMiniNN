# ElMasriMiniNN
A NumPy-only mini deep learning framework with dynamic autograd.


ElMasriMiniNN/
├── README.md
├── pyproject.toml                  # makes it pip-installable (pip install -e .)
├── YourlastnameMiniNN/
│   ├── __init__.py                 # exposes Tensor, no_grad, nn, optim, utils
│   │
│   ├── autograd/                   # Phase 1: the engine
│   │   ├── __init__.py
│   │   ├── tensor.py               # Tensor: data, grad, creator, requires_grad,
│   │   │                           #   operator overloading, backward()
│   │   ├── function.py             # Function base class (stateless, weakref creator)
│   │   ├── grad_mode.py            # no_grad context manager + global flag
│   │   └── ops/                    # one Function subclass per math op
│   │       ├── __init__.py
│   │       ├── arithmetic.py       # Add, Sub, Mul, Div, Pow, Neg
│   │       ├── linalg.py           # MatMul, Transpose
│   │       ├── reduction.py        # Sum, Mean, Max
│   │       ├── shape.py            # Reshape, Flatten, Concat/Stack, Slice
│   │       ├── elementwise.py      # Exp, Log, Sqrt
│   │       ├── activation.py       # ReLU, Sigmoid, Tanh, Softmax, LogSoftmax
│   │       ├── conv.py             # Conv2dFunction (uses im2col)
│   │       ├── pooling.py          # MaxPool2dFunction
│   │       └── normalization.py    # BatchNorm2dFunction
│   │
│   ├── nn/                         # Phase 2: structure and layers
│   │   ├── __init__.py
│   │   ├── parameter.py            # Parameter(Tensor)
│   │   ├── module.py               # Module: __setattr__, parameters(), train/eval
│   │   ├── containers.py           # Sequential, ModuleList
│   │   ├── init.py                 # Xavier/Kaiming initializers
│   │   ├── functional.py           # thin wrappers: F.relu, F.softmax, ...
│   │   └── modules/
│   │       ├── linear.py           # Linear
│   │       ├── conv.py             # Conv2d
│   │       ├── pooling.py          # MaxPool2d
│   │       ├── normalization.py    # BatchNorm2d
│   │       ├── activation.py       # ReLU, Sigmoid, Tanh, Softmax (as Modules)
│   │       ├── loss.py             # MSELoss, CrossEntropyLoss
│   │       ├── rnn.py              # RNNCell, LSTMCell
│   │       └── blocks.py           # optional: VGGBlock helpers
│   │
│   ├── optim/                      # Phase 3
│   │   ├── __init__.py
│   │   ├── optimizer.py            # Optimizer base: params, zero_grad(), step()
│   │   └── sgd.py                  # SGD with momentum
│   │
│   └── utils/
│       ├── __init__.py
│       ├── data/                   # Phase 4
│       │   ├── dataset.py          # Dataset, TensorDataset
│       │   └── dataloader.py       # DataLoader
│       ├── im2col.py               # im2col / col2im helpers for conv
│       └── gradcheck.py            # finite-difference gradient checker
│
├── tests/
│   ├── test_tensor.py              # accumulation, broadcasting, backward order
│   ├── test_ops.py                 # gradcheck on every Function
│   ├── test_module.py              # __setattr__, nested parameters(), ModuleList
│   ├── test_optim.py               # SGD, momentum, zero_grad, data-only update
│   ├── test_dataloader.py          # shuffle per epoch, drop_last, len
│   ├── test_layers.py              # Conv2d, BatchNorm2d, pooling vs. hand values
│   └── test_vs_pytorch.py          # optional: compare to torch if installed
│
└── examples/
    ├── 01_xor_mlp.py
    ├── 02_mnist_mlp.py
    ├── 03_rnn_sequence.py
    ├── 04_lstm_sequence.py
    └── 05_vgg_mnist.py