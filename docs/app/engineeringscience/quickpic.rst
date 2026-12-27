.. _QuickPIC:

QuickPIC
=================

QuickPIC 是基于 UPIC 框架开发的 3D 并行（MPI & OpenMP Hybrid）准静态 PIC 代码。QuickPIC 可以有效地模拟基于等离子体的加速器问题。

运行QuickPIC的方式
--------------------

请在新目录中准备算例副本，检查输入文件。若目标目录已存在，请换用其他空目录。

.. code:: bash

   mkdir ~/quickpic && cd ~/quickpic && \
       cp -r /lustre/opt/contribute/cascadelake/quickpic/packet/QuickPIC-OpenSource/source ./ && \
       cd source

将以下脚本保存为 ``quickpic.slurm``，由 Slurm 在分配到的计算节点上启动 2 个 MPI 进程。

.. code:: bash

   #!/bin/bash
   #SBATCH -p cpu
   #SBATCH -N 1
   #SBATCH -n 2
   #SBATCH -c 1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc/9.3.0-gcc-4.8.5
   module load openmpi/3.1.5-gcc-9.3.0
   export PATH=$PATH:/lustre/opt/contribute/cascadelake/quickpic/install/HDF5/bin:/lustre/opt/contribute/cascadelake/quickpic/packet/QuickPIC-OpenSource/source
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/lustre/opt/contribute/cascadelake/quickpic/install/SZIP/lib:/lustre/opt/contribute/cascadelake/quickpic/install/ZLIB/lib:/lustre/opt/contribute/cascadelake/quickpic/install/HDF5/lib:/lustre/opt/contribute/cascadelake/quickpic/install/json/jsonfortran-gnu-6.10.0/lib

   export OMP_NUM_THREADS=1
   mpirun -np "$SLURM_NTASKS" ./qpic.e

在包含 ``qpic.e`` 和输入文件的 ``source`` 目录提交作业。

.. code:: bash

   sbatch quickpic.slurm
