PyTorch Geometric (PyG)
=======================

简介
----

PyTorch Geometric (PyG) 是基于PyTorch的图神经网络(Graph Neural Networks, GNNs)训练工具包。
PyG依赖的PyTorch提供CPU和GPU版本，这个文档将介绍如何在思源一号上安装GPU版PyG 2.3.1，并在A100加速卡上运行算例。
如果您需要在CPU或者使用DGX2上的V100加速卡上运行PyG，您可以咨询技术服务团队。

安装PyG
--------

我们将申请思源一号上的1个计算节点用于执行安装流程。
PyG将被安装到名为 ``pyg-gpu-a100`` 的Conda环境中。

申请计算节点：

.. code:: bash

    $ srun -p 64c512g -n 1 --pty /bin/bash

在计算节点上加载模块，创建并激活 ``pyg-gpu-a100`` 环境：

.. code:: bash

    $ module load miniconda3
    $ conda create -n pyg-gpu-a100 --override-channels -c pytorch -c nvidia -c conda-forge python=3.10 pip pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 "numpy<2" "mkl<2024.1"
    $ source activate pyg-gpu-a100
    $ python -c "import torch; print(torch.__version__, torch.version.cuda)"

请先核对 PyTorch 2.0.1 和 CUDA 11.8 的版本，再继续安装。此处按历史算例选择 NumPy 1.x，并限制 MKL 版本，避免旧版 PyTorch 导入时出现 `iJIT_NotifyEvent 错误 <https://github.com/pytorch/pytorch/issues/123097>`__ 。此时仍在 CPU 节点，无需检测显卡。

安装与 PyTorch 2.0.x 和 CUDA 11.8 匹配的 PyG 扩展。这个系列的预编译包共用 ``torch-2.0.0+cu118`` 索引。

.. code:: bash

    $ python -m pip install --only-binary=:all: pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

安装PyG：

.. code:: bash

    $ python -m pip install torch_geometric==2.3.1

安装完成后，在上述 CPU 交互会话中执行 ``exit`` 返回登录节点，再申请 GPU 资源。

以交互式方式使用PyG
-------------------

我们将申请A100计算资源，激活 ``pyg-gpu-a100`` 环境后，运行 PyG 示例程序。

申请A100计算资源：

.. code:: bash

    $ srun -p a100 -N 1 -n 1 --gres=gpu:1 --cpus-per-task=16 --pty /bin/bash

加载模块，激活 ``pyg-gpu-a100`` 环境：

.. code:: bash

    $ module load miniconda3
    $ source activate pyg-gpu-a100

检查 PyTorch 版本、构建时使用的 CUDA 版本以及 GPU 是否可用。``nvidia-smi`` 显示驱动支持的 CUDA 版本上限，两处版本号不必相同。

.. code:: bash

    $ python -c "import torch; print(torch.__version__)"
    2.0.1
    $ python -c "import torch; print(torch.version.cuda)"
    11.8
    $ python -c "import torch; print(torch.cuda.is_available())"
    True
    $ nvidia-smi | head -4
    +-----------------------------------------------------------------------------+
    | NVIDIA-SMI 525.85.12    Driver Version: 525.85.12    CUDA Version: 12.0     |
    |-------------------------------+----------------------+----------------------+

下载并解压算例：

.. code:: bash

    $ wget https://codeload.github.com/pyg-team/pytorch_geometric/tar.gz/refs/tags/2.3.1 -O pyg-2.3.1.tar.gz
    $ tar xzvpf pyg-2.3.1.tar.gz
    $ cd pytorch_geometric-2.3.1/examples

确认 GPU 可用后，运行 ``dna.py``。如果 CUDA 不可用，该算例会自动改用 CPU。

.. code:: bash

    $ python dna.py
    ...
    Epoch: 200, Train: 0.9945, Val: 0.8856, Test: 0.8584

以SLURM批处理方式使用PyG
------------------------

若改用批处理方式，请先执行 ``exit`` 释放交互式 GPU 作业。返回登录节点后进入上述 ``pytorch_geometric-2.3.1/examples`` 目录，将以下脚本保存为 ``pyg.slurm`` 并运行 ``sbatch pyg.slurm``。

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=pyg
    #SBATCH --partition=a100
    #SBATCH --nodes=1
    #SBATCH --ntasks-per-node=1
    #SBATCH --cpus-per-task=16
    #SBATCH --gres=gpu:1
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    module load miniconda3
    source activate pyg-gpu-a100 || exit 1

    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA unavailable')" || exit 1
    python dna.py

参考资料
--------

* PyTorch Geometric (PyG) https://pytorch-geometric.readthedocs.io/
* PyTorch https://pytorch.org
