.. _gpumd:

GPUMD
=====

简介
----

GPUMD 是一款在GPU上实现的通用分子动力学软件包。GPUMD可以实现对金属、半导体、有机物等各类材料的高效率和高性价比的分子动力学模拟。GPUMD 提供极为高效NEP机器学习势函数，实现NEP训练与应用的无缝衔接，将量子力学精度的模拟扩展至介观尺度。

从源码编译 GPUMD 方法
------------------------

以下以思源一号的 A100 为目标。请在已申请的计算节点中核对 CUDA、主机编译器和 ``nvcc`` 版本。示例使用 `上游 Makefile <https://github.com/brucefan1983/GPUMD/blob/master/src/makefile>`__ 的 ``CUDA_ARCH`` 变量。若为 π2.0 的 V100 编译，使用支持该架构的工具链，并将 ``sm_80`` 改为 ``sm_70``。

.. code:: bash

   git clone https://github.com/brucefan1983/GPUMD.git && cd GPUMD/src && \
       module load cuda/11.8.0 && make CUDA_ARCH=-arch=sm_80

编译成功后，可在 ``GPUMD/src`` 中找到 ``gpumd`` 和 ``nep`` 等可执行文件。

运行 GPUMD 方法
----------------

GPUMD 已作为环境模块安装在 π 和思源一号集群上。要运行模拟，请遵循以下步骤。

1. 加载模块

.. code:: bash

   module load gpumd

2. 进入数据目录。请在含有 ``run.in``、``model.xyz`` 及相应势函数文件的目录中保存并提交作业脚本。若使用源码中的示例，请进入 ``examples`` 下具体的算例子目录。

.. code:: bash

   cd /path/to/your/data_directory  # 替换为实际算例路径

3. 执行模拟

.. attention::

   严禁在登录节点上直接运行 ``gpumd``。你必须通过 Slurm 调度系统将作业提交到 GPU 计算分区

在 π 上运行
~~~~~~~~~~~

脚本如下 test1.slurm

.. code:: bash

   #!/bin/bash 

   #SBATCH -J gpumd_example 
   #SBATCH -p dgx2 
   #SBATCH -N 1
   #SBATCH -n 1
   #SBATCH --gres=gpu:1
   #SBATCH -o %j.out 
   #SBATCH -e %j.err 

   module load gpumd

   # 设置资源限制，防止某些模拟意外终止 
   ulimit -s unlimited 
   ulimit -l unlimited

   # 在提交作业的算例目录中运行
   srun gpumd

提交作业

.. code:: bash

   $ sbatch test1.slurm

在思源一号上运行
~~~~~~~~~~~~~~~~

脚本如下 test2.slurm。两个集群的示例均使用预装模块。若改用自行编译的程序，请将 ``gpumd`` 换为其绝对路径。

.. code:: bash

   #!/bin/bash 

   #SBATCH -J gpumd_example 
   #SBATCH -p a100 
   #SBATCH -N 1
   #SBATCH -n 1
   #SBATCH --gres=gpu:1
   #SBATCH -o %j.out 
   #SBATCH -e %j.err 

   # 设置资源限制，防止某些模拟意外终止 
   ulimit -s unlimited 
   ulimit -l unlimited

   module load gpumd
   srun gpumd

提交作业

.. code:: bash

   $ sbatch test2.slurm

若要用 ``nep`` 训练势函数，请另在包含 ``nep.in`` 和训练数据的目录中提交，将运行命令改为 ``srun nep``。

参考资料
--------

-  `GPUMD 官网 <https://gpumd.org/>`__
-  `GPUMD 示例 <https://github.com/brucefan1983/GPUMD/tree/master/examples>`__