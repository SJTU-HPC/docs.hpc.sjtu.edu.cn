.. _keras:
.. _app-ai-keras:

Keras
=====

简介
----

Keras 是一个用 Python 编写的高级神经网络 API，它能够以 TensorFlow, CNTK, 或者 Theano 作为后端运行。Keras 的开发重点是支持快速的实验。能够以最小的时延把你的想法转换为实验结果，是做好研究的关键。

如果你在以下情况下需要深度学习库，请使用 Keras：
- 允许简单而快速的原型设计（由于用户友好，高度模块化，可扩展性）。
- 同时支持卷积神经网络和循环神经网络，以及两者的组合。
- 在 CPU 和 GPU 上无缝运行。


准备 Keras 运行环境
----------------------

以下演示如何复现校方算例使用的 TensorFlow 2.8.0 环境。版本较旧，仅供复现。请在准备运行作业的集群上选用未使用的环境名，本例使用 ``kerastest`` 。同名环境已存在时，请先检查其内容或在下文统一换用新名称。

算例仓库中的 ``environment.yml`` 指定 CUDA 11.0，未明确指定 cuDNN 版本，也未列出脚本直接导入的 Matplotlib。这里按 `TensorFlow 官方测试组合 <https://www.tensorflow.org/install/source#gpu>`__ 使用 CUDA 11.2 和 cuDNN 8.1，并为 ``plot_model`` 安装 Graphviz 和 pydot。

.. code:: bash

   module load miniconda3
   conda create -n kerastest --override-channels -c conda-forge python=3.8 pip cudatoolkit=11.2 cudnn=8.1 graphviz
   source activate kerastest
   python -m pip install tensorflow-gpu==2.8.0 keras==2.8.0 "numpy<1.24" protobuf==3.20.3 matplotlib Pillow "pydot<2"
   python -m pip check
   dot -V
   python -c 'import tensorflow as tf, matplotlib, PIL, pydot; print(tf.__version__)'

确认版本为 2.8.0 且依赖检查通过，再进行 GPU 测试。安装或加载环境失败时，请先解决报错。

检查 GPU 可见性
----------------------

将对应集群的脚本保存为 ``slurm.test`` 。如果程序找不到 GPU，脚本会以失败状态退出。

在 dgx2 队列上，使用 1 张卡（gres=gpu:1），每个任务使用 6 个 CPU 核心（``--cpus-per-task 6``）

.. code:: bash

   #!/bin/bash

   #SBATCH -J keras
   #SBATCH --partition=dgx2
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -n 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -N 1
   #SBATCH --cpus-per-task 6
   #SBATCH --gres=gpu:1

   ulimit -l unlimited
   ulimit -s unlimited
   
   module load miniconda3
   source activate kerastest || exit 1
   export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   python -c 'import sys, tensorflow as tf; g = tf.config.list_physical_devices("GPU"); print(g); sys.exit(0 if g else 1)'


在 A100 队列上，使用 1 张卡（gres=gpu:1），每个任务使用 6 个 CPU 核心（``--cpus-per-task 6``）

.. code:: bash

   #!/bin/bash

   #SBATCH -J keras
   #SBATCH --partition=a100
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -n 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -N 1
   #SBATCH --cpus-per-task 6
   #SBATCH --gres=gpu:1

   ulimit -l unlimited
   ulimit -s unlimited

   module load miniconda3
   source activate kerastest || exit 1
   export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   python -c 'import sys, tensorflow as tf; g = tf.config.list_physical_devices("GPU"); print(g); sys.exit(0 if g else 1)'


在对应集群登录节点上提交检查作业。

.. code:: bash

   $ sbatch slurm.test


算例测试
-------------------
下方使用 `超算中心的图片分类算例 <https://github.com/SJTU-HPC/HPCTesting/blob/b8d68d0c1722e8b4084b0c4795d68e970549aeb6/keras/case1/image_classification_from_scratch.py>`__ 和上面创建的 ``kerastest`` 环境。

.. warning::

   该程序会删除检测不合格的图片，并按固定文件名保存模型。请在新目录中使用刚解压的样例副本，勿使用原始科研数据或指向它的链接。不要在同一目录中同时运行多个作业。

以下命令在新目录 ``keras-example`` 中下载算例。若已有 ``HPCTesting``，也可将其中的 ``keras/case1/image_classification_from_scratch.py`` 复制到新的空目录并进入该目录。

.. code:: console

   $ git clone https://github.com/SJTU-HPC/HPCTesting.git keras-example && cd keras-example/keras/case1

确认进入本次使用的目录后，再下载并解压 `微软示例数据集 <https://www.microsoft.com/en-us/download/details.aspx?id=54765>`__ 。若下载失败，请勿继续解压。

.. code:: console

   $ curl -fLO https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip
   $ unzip -q kagglecatsanddogs_5340.zip

确认当前目录中有 ``PetImages/Cat``、``PetImages/Dog`` 和 ``image_classification_from_scratch.py`` 。在这个目录中保存并提交下方作业脚本。

在π 超算上，使用如下脚本来提交该算例作业：

.. code:: bash

   #!/bin/bash
   #SBATCH -p dgx2
   #SBATCH -N 1
   #SBATCH -n 1
   #SBATCH --ntasks-per-node 1
   #SBATCH --cpus-per-task 6 
   #SBATCH --gres gpu:1

   test -f image_classification_from_scratch.py && test -d PetImages/Cat && test -d PetImages/Dog || exit 1
   module load miniconda3
   source activate kerastest || exit 1
   export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   python -c 'import sys, tensorflow as tf; sys.exit(0 if tf.config.list_physical_devices("GPU") else "GPU unavailable")' || exit 1
   python image_classification_from_scratch.py


在思源一号上，使用如下脚本来提交该算例作业：

.. code:: bash

   #!/bin/bash
   #SBATCH -p a100
   #SBATCH -N 1
   #SBATCH -n 1
   #SBATCH --ntasks-per-node 1
   #SBATCH --cpus-per-task 6 
   #SBATCH --gres gpu:1

   test -f image_classification_from_scratch.py && test -d PetImages/Cat && test -d PetImages/Dog || exit 1
   module load miniconda3
   source activate kerastest || exit 1
   export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   python -c 'import sys, tensorflow as tf; sys.exit(0 if tf.config.list_physical_devices("GPU") else "GPU unavailable")' || exit 1
   python image_classification_from_scratch.py

将以上脚本保存为 ``test.slurm`` ，使用 ``sbatch test.slurm`` 来交作业。

参考资料
--------

-  `Keras 官网 <https://keras.io/>`__
