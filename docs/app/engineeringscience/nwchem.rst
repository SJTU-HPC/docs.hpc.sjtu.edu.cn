.. _nwchem:

NWChem
======

简介
----

NWChem provides many methods for computing the properties of molecular and periodic systems using standard quantum mechanical descriptions of the electronic wavefunction or density. Its classical molecular dynamics capabilities provide for the simulation of macromolecules and solutions, including the computation of free energies using a variety of force fields. These approaches may be combined to perform mixed quantum-mechanics and molecular-mechanics simulations.

NWChem software can handle:

.. hlist::
   :columns: 2

   - Biomolecules, nanostructures, and solid-state
   - From quantum to classical, and all combinations
   - Ground and excited-states
   - Gaussian basis functions or plane-waves
   - Scaling from one to thousands of processors
   - Properties and relativistic effects

可用的版本
----------

+--------+---------+----------+-----------------------------------------------------------+
| 版本   | 平台    | 构建方式 | 模块名                                                    |
+========+=========+==========+===========================================================+
| 6.8.1  | |cpu|   | Spack    | nwchem/6.8.1-intel-19.0.4-impi                            |
+--------+---------+----------+-----------------------------------------------------------+

算例下载
--------

.. code-block:: bash

   mkdir ~/nwchem-c240 && cd ~/nwchem-c240 && \
       wget https://nwchemgit.github.io/c240_631gs.nw

检查下载的输入文件。只有在存在 ``scratch_dir`` 且指定的目录不可用时，才需要把它改为有足够空间的可写目录。不要按行号删除，当前样例的第 6 行是空行。

运行示例
--------

下面是 10 个 MPI 进程的提交示例。请先核对资源，再将脚本保存为同一目录下的 ``test.slurm``。

.. warning::

   样例中每个进程的 ``memory`` 配置包含 stack 2000 MB、heap 200 MB 和 global 2000 MB，合计 4200 MB，另有程序开销。π 2.0 的 ``cpu`` 队列每核配比为 4G。请按实际可用内存和算例需求调整资源或输入参数，避免作业因内存不足而退出。

.. code-block:: bash
   :emphasize-lines: 3,7,15

   #!/bin/bash
   #SBATCH --job-name=nwchem
   #SBATCH --partition=cpu
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=10

   ulimit -l unlimited
   ulimit -s unlimited

   module load intel/19.0.4
   module load nwchem/6.8.1-intel-19.0.4-impi

   mpirun -np $SLURM_NTASKS nwchem c240_631gs.nw > c240_631gs.out

.. warning:: 
   
   软件运行需要库环境，加载时会自动创建 ``~/.nwchemrc`` 文件。

使用如下脚本提交作业

.. code:: bash

   sbatch test.slurm

请检查 ``c240_631gs.out`` 中的收敛信息和警告。此性能测试输入将自洽迭代限制为 4 次，且 ``task dft energy ignore`` 允许任务失败后继续执行。作业结束并不代表计算已收敛。

运行时间
--------

**π2.0**

+---------------+---------------+---------------+
| nwchem/6.8.1-intel-19.0.4-impi                |
+===============+===============+===============+
| 核数          | 10            | 20            |
+---------------+---------------+---------------+
| CPU_time      | 1h50m37s      | 54m44s        |
+---------------+---------------+---------------+

参考资料
--------

-  `NWChem 内存设置 <https://nwchemgit.github.io/Memory.html>`__
-  `NWChem TASK 指令和 ignore 选项 <https://nwchemgit.github.io/TASK.html>`__
