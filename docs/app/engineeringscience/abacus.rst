.. _abacus:

ABACUS
======

简介
----

ABACUS是一个专为大规模电子结构模拟而设计的开源软件包。该软件自2007年以来由中国科学技术大学中国科学院量子信息重点实验室的团队开发。

运行 ABACUS 方法
----------------

π和思源一号集群已经安装好了ABACUS运行环境。要运行模拟，请遵循以下步骤。

在含有计算输入文件的数据目录中保存以下脚本为 ``abacus.slurm``。用脚本参数选择对应集群的环境，申请 4 个 MPI 进程，每个进程使用 1 个线程。

.. code:: bash

   #!/bin/bash
   #SBATCH -N 1
   #SBATCH -n 4
   #SBATCH -c 1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load miniconda3 || exit 1
   source activate "${1:?请指定 ABACUS 环境路径}" || exit 1
   export OMP_NUM_THREADS=1
   mpirun -n "$SLURM_NTASKS" abacus

在同一目录按所在集群选择一条命令提交。不要在登录节点直接运行模拟。

π超算
~~~~~

.. code:: bash

   sbatch -p cpu abacus.slurm /lustre/share/conda_env/abacus_env

思源一号
~~~~~~~~

.. code:: bash

   sbatch -p 64c512g abacus.slurm /dssg/share/conda_env/abacus_env

参考资料
--------

-  `ABACUS 官网 <https://abacus.deepmodeling.com/en/latest/quick_start/easy_install.html>`__