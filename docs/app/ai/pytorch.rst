.. _pytorch:
.. _app-ai-pytorch:

PyTorch
=======

简介
----

PyTorch 是一个 Python 优先的深度学习框架，也是使用 GPU 和 CPU
优化的深度学习张量库，能够在强大的 GPU
加速基础上实现张量和动态神经网络。同时，PyTorch
主要为开发者提供两种高层面的功能：

1. 使用强大的 GPU 加速的 Tensor 计算（类似 numpy）；
2. 构建 autograd 系统的深度神经网络。

通常，人们使用 PyTorch 的原因通常有二：

1. 作为 numpy 的替代，以便使用强大的 GPU；
2. 将其作为一个能提供最大的灵活性和速度的深度学习研究平台


π 超算上的 PyTorch
----------------------

π 超算上可用 miniconda 自行安装 PyTorch，也可用已预置的 NVIDIA 提供的 NGC
镜像 ``pytorch-1.6.0``。

+----------+----------------+----------+---------------------------------------------------+
|版本      |平台            |构建方式  |名称                                               |
+==========+================+==========+===================================================+
| 1.6.0    |  |gpu|         | 容器     |/lustre/share/singularity/modules/pytorch/1.6.0.sif|
+----------+----------------+----------+---------------------------------------------------+
| 1.6.0    |  |gpu|         | 容器     |/dssg/share/imgs/pytorch/1.6.0.sif思源平台         |
+----------+----------------+----------+---------------------------------------------------+



使用 miniconda 安装 PyTorch
---------------------------------

以下用 `PyTorch 官方历史版本 <https://pytorch.org/get-started/previous-versions/>`__ 的 2.0.1 与 CUDA 11.8 组合演示 GPU 版安装，采用 NumPy 1.x 和 MKL 2024.0 或更早版本。安装后请确认 ``torch.version.cuda`` 显示 ``11.8`` 。以下 Conda 环境与后文的预置镜像相互独立。

.. code:: bash

   $ module load miniconda3
   $ conda create -n pytorch-env --override-channels -c pytorch -c nvidia -c conda-forge python=3.10 pip pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 "numpy<2" "mkl<2024.1"
   $ source activate pytorch-env
   $ python -c "import torch; print(torch.__version__, torch.version.cuda)"

提交 PyTorch 作业
----------------------

示例：以下脚本仅在默认 GPU 上创建一个张量，申请 1 个节点、1 块 GPU 和 6 个 CPU 核心。脚本名称可设为 slurm.test。

在DGX-2队列上提交pytorch作业：

.. code:: bash

   #!/bin/bash
   #SBATCH -J test
   #SBATCH -p dgx2
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=6
   #SBATCH --gres=gpu:1

   module load miniconda3
   source activate pytorch-env || exit 1

   python -c 'import torch; print(torch.__version__); print(torch.zeros(10,10).cuda().shape)'


在 A100 队列上提交 pytorch作业：

.. code:: bash

   #!/bin/bash
   #SBATCH -J test
   #SBATCH -p a100
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=6
   #SBATCH --gres=gpu:1

   module load miniconda3
   source activate pytorch-env || exit 1

   python -c 'import torch; print(torch.__version__); print(torch.zeros(10,10).cuda().shape)'

使用以下指令提交作业

.. code:: bash

   $ sbatch slurm.test


使用 π 集群提供的 PyTorch
--------------------------------

π 超算中已经预置了 `NVIDIA GPU CLOUD <https://catalog.ngc.nvidia.com/>`__
提供的优化镜像，通过调用该镜像即可运行 PyTorch
作业，无需单独安装，目前版本为 ``pytorch/1.6.0``\ 。

查看π 超算上已编译的软件模块:

.. code:: bash

   module av pytorch

调用该模块:

.. code:: bash

   module load pytorch/1.6.0

以下 slurm 脚本在 dgx2 队列上使用 1 块 GPU 和 6 个 CPU 核心。脚本名称可设为 slurm.test。

.. code:: bash

   #!/bin/bash
   #SBATCH -J test
   #SBATCH -p dgx2
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=6
   #SBATCH --gres=gpu:1

   module load pytorch/1.6.0

   python -c 'import torch; print(torch.__version__); print(torch.zeros(10,10).cuda().shape)'

使用如下指令提交：

.. code:: bash

   $ sbatch slurm.test


查看思源一号上已编译的软件模块:

.. code:: bash
   
   module use /dssg/share/imgs/
   module av pytorch

调用该模块:

.. code:: bash

   module load pytorch/1.6.0

以下 slurm 脚本在 A100 队列上使用 1 块 GPU 和 6 个 CPU 核心。脚本名称可设为 slurm.test。

.. code:: bash

   #!/bin/bash
   #SBATCH -J test
   #SBATCH -p a100
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=6
   #SBATCH --gres=gpu:1

   module use /dssg/share/imgs/
   module load pytorch/1.6.0

   python -c 'import torch; print(torch.__version__); print(torch.zeros(10,10).cuda().shape)'

使用如下指令提交：

.. code:: bash

   $ sbatch slurm.test


Pytorch单卡性能测试
---------------------
算例下载（如已有 ``HPCTesting``，直接进入对应目录）：

.. code:: console

   $ git clone https://github.com/SJTU-HPC/HPCTesting.git
   $ cd HPCTesting/pytorch-gpu-benchmark

分别选用目标集群的脚本，在 ``benchmark_models.py`` 所在目录中保存为 ``benchmark.slurm``，确认 ``--folder`` 指定的结果目录尚不存在或换用新名称，再运行 ``sbatch benchmark.slurm`` 。

DGX-2运行脚本：

.. code:: bash

   #!/bin/bash
   #SBATCH -p dgx2
   #SBATCH -n 1
   #SBATCH --ntasks-per-node 1
   #SBATCH --cpus-per-task 6 
   #SBATCH --gres gpu:1
   #SBATCH -N 1

   singularity  run --nv   /lustre/share/singularity/modules/pytorch/1.6.0.sif python benchmark_models.py --folder v100 -w 10 -n 5  -b 32 -g 1


A100运行脚本：

.. code:: bash

   #!/bin/bash

   #SBATCH -p a100
   #SBATCH -n 1
   #SBATCH --ntasks-per-node 1
   #SBATCH --cpus-per-task 6 
   #SBATCH --gres gpu:1
   #SBATCH -N 1

   singularity  run --nv   /dssg/share/imgs/pytorch/1.6.0.sif python benchmark_models.py --folder a100 -w 10 -n 5  -b 32 -g 1


DGX-2测试结果将被放在 ``v100`` 文件夹内，A100测试结果将被放在 ``a100`` 文件夹内，其中包含 CSV 文件、配置及系统信息。


单卡测试历史结果（仅供参考）：

resnet18,resnet34,resnet50,resnet101,resnet152,resnext50_32x4d,resnext101_32x8d,wide_resnet50_2,wide_resnet101_2模型的平均batch耗时如下：

+--------------------------------------+
| pytorch                              |
+=========+=========+=========+========+
|partition| mode    |precision|ms/batch|
+---------+---------+---------+--------+
| v100    | train   | double  |   471  |
+---------+---------+---------+--------+
| v100    | train   | float   |  180   |
+---------+---------+---------+--------+
| v100    | train   | half    |     91 |
+---------+---------+---------+--------+
| v100    |inference| double  |    148 |
+---------+---------+---------+--------+
| v100    |inference| float   |    63  |
+---------+---------+---------+--------+
| v100    |inference| half    |    26  |
+---------+---------+---------+--------+
| a100    | train   | double  |   350  |
+---------+---------+---------+--------+
| a100    | train   | float   |    78  |
+---------+---------+---------+--------+
| a100    | train   | half    |     60 |
+---------+---------+---------+--------+
| a100    |inference| double  |   107  |
+---------+---------+---------+--------+
| a100    |inference| float   |    25  |
+---------+---------+---------+--------+
| a100    |inference| half    |     16 |
+---------+---------+---------+--------+

Pytorch双卡性能测试
---------------------

本算例由一个 Python 主进程通过 ``DataParallel`` 使用两块 GPU。``--gres gpu:2`` 向 Slurm 申请两块卡，``-g 2`` 让算例启用双卡并行。
``-b 16`` 表示每块卡处理 16 个样本，总 batch size 为 32，与上面的单卡测试一致。

如已下载单卡算例，请在同一目录运行双卡测试。首次使用时执行以下命令。两套集群各自使用对应的文件系统。

.. code:: console

   $ git clone https://github.com/SJTU-HPC/HPCTesting.git
   $ cd HPCTesting/pytorch-gpu-benchmark

分别选用目标集群的脚本，在 ``benchmark_models.py`` 所在目录中保存为 ``benchmark.slurm``，确认 ``--folder`` 指定的结果目录尚不存在或换用新名称，再运行 ``sbatch benchmark.slurm`` 。

DGX-2运行脚本：

.. code:: bash

   #!/bin/bash
   #SBATCH -p dgx2
   #SBATCH -n 1
   #SBATCH --cpus-per-task 12
   #SBATCH --gres gpu:2
   #SBATCH -N 1

   singularity  run --nv   /lustre/share/singularity/modules/pytorch/1.6.0.sif python benchmark_models.py --folder v100-2gpu -w 10 -n 5  -b 16 -g 2


A100运行脚本：

.. code:: bash

   #!/bin/bash

   #SBATCH -p a100
   #SBATCH -n 1
   #SBATCH --cpus-per-task 12
   #SBATCH --gres gpu:2
   #SBATCH -N 1

   singularity  run --nv   /dssg/share/imgs/pytorch/1.6.0.sif python benchmark_models.py --folder a100-2gpu -w 10 -n 5  -b 16 -g 2


双卡结果分别保存在 ``v100-2gpu`` 和 ``a100-2gpu`` 目录，以免覆盖单卡测试的配置。可检查目录中的 ``config.json``，确认 ``NUM_GPU`` 为 2、``BATCH_SIZE`` 为 32。该文件在测试开始前写入。请同时检查本次作业状态、三种精度的训练和推理 CSV（共 6 份），以及 ``system_info.txt`` 末尾的 ``benchmark end`` 记录。


以下为历史记录，未用以上修订后的双卡脚本重新测量。请勿据此计算修订后脚本的双卡加速比。

resnet18,resnet34,resnet50,resnet101,resnet152,resnext50_32x4d,resnext101_32x8d,wide_resnet50_2,wide_resnet101_2模型的平均batch耗时如下：

+--------------------------------------+
| pytorch                              |
+=========+=========+=========+========+
|partition| mode    |precision|ms/batch|
+---------+---------+---------+--------+
| v100    | train   | double  |     289|
+---------+---------+---------+--------+
| v100    | train   | float   |    134 |
+---------+---------+---------+--------+
| v100    | train   | half    |     79 |
+---------+---------+---------+--------+
| v100    |inference| double  |    102 |
+---------+---------+---------+--------+
| v100    |inference| float   |    56  |
+---------+---------+---------+--------+
| v100    |inference| half    |     38 |
+---------+---------+---------+--------+
| a100    | train   | double  |   213  |
+---------+---------+---------+--------+
| a100    | train   | float   |    68  |
+---------+---------+---------+--------+
| a100    | train   | half    |   57   |
+---------+---------+---------+--------+
| a100    |inference| double  |    69  |
+---------+---------+---------+--------+
| a100    |inference| float   |  30    |
+---------+---------+---------+--------+
| a100    |inference| half    |   25   |
+---------+---------+---------+--------+

建议
----------------
A100 显卡的内存为40GB，而V100显卡内存为32GB。从测试结果也可以看出，A100无论是训练还是推理，在单精度、双精度、半精度的计算速度均大幅领先于 V100，推荐大家使用思源一号的 A100队列提交pytorch作业。


参考资料
--------

-  `PyTorch官网 <https://pytorch.org/>`__
-  `NVIDIA GPU CLOUD <https://catalog.ngc.nvidia.com/>`__
