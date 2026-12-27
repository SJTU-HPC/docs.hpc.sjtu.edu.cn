mdtest
========

简介
~~~~~
mdtest是一个用于测试文件系统性能的基准测试工具，特别用于测量文件系统的元数据性能，如创建、查找、读取和删除文件和目录。这个工具通常用于评估并行文件系统、分布式文件系统和对象存储系统的性能，以及它们在高性能计算（HPC）和大规模数据存储环境中的表现。

主要功能
~~~~~~~~~~
mdtest 的主要功能包括：

1. 创建和删除文件/目录：mdtest可以模拟并记录文件和目录的创建和删除操作，以便评估文件系统在处理这些操作时的性能。
2. 统计文件/目录：工具可以执行文件和目录的统计操作，以评估文件系统执行元数据查询的性能。
3. 读取文件：mdtest可以模拟从文件中读取数据的操作，以便评估文件系统的读取性能。
4. 随机操作：mdtest可以配置为执行随机操作，以评估文件系统的随机访问性能。
5. 可定制性：工具提供了多个命令行选项，可以用于配置测试的参数，如目录结构的深度、分支因子、迭代次数、并发性等。
6. 并行性：mdtest可以在多个并行任务之间执行测试，以模拟多用户或多任务环境下的文件系统性能。
7. 输出和报告：mdtest生成性能数据的输出，允许用户分析文件系统性能，并生成报告以帮助优化和调整文件系统配置。

mdtest是一个有用的工具，可帮助管理员和研究人员评估和比较不同文件系统的性能，特别是在高性能计算环境中，其中文件系统的性能至关重要。

集群上部署的mdtest
~~~~~~~~~~~~~~~~~~~~~
mdtest 随 IOR 一起安装。加载 ``ior`` 模块后，使用 ``mdtest`` 命令运行元数据测试。

======== ======== ============ =================================
**版本** **平台** **构建方式** **模块名**
======== ======== ============ =================================
3.3.0    思源一号 spack        ior/3.3.0-gcc-11.2.0-openmpi
3.3.0    Pi2.0    spack        ior/3.3.0-gcc-9.2.0-openmpi-4.0.5
======== ======== ============ =================================

mdtest 用法
~~~~~~~~~~~~~

选项含义
---------

以下为 3.3.0 版的常用选项。可用 ``mdtest -h`` 查看当前构建支持的选项。

::

       -a：选择 I/O 接口（如 POSIX）
       -b：分层目录结构的分支因子
       -c：集体创建：任务0执行所有创建和删除操作
       -C：仅创建文件/目录
       -d：测试运行的目录
       -D：仅对目录执行测试（不包括文件）
       -e：从每个文件中读取的字节数
       -E：仅读取文件
       -f：测试的起始任务数
       -F：仅对文件执行测试（不包括目录）
       -g：使用全局默认目录布局，覆盖继承的条带布局（需编译时启用 Lustre 支持）
       -h：打印帮助信息
       -i：测试运行的迭代次数
       -I：每个树节点的项目数    
       -l：测试的结束任务数
       -L：仅在叶子级别创建文件/目录
       -n：每个任务将创建/统计/删除＃个文件/目录
       -N：文件/目录统计之间相邻任务的步幅＃（本地=0）
       -p：迭代前延迟（以秒为单位）
       -r：仅删除文件/目录
       -R：随机执行 stat 操作，可用 --random-seed 指定种子
       -s：两次测试之间任务数的增量
       -S：共享文件访问（仅限文件，不包括目录）
       -t：唯一工作目录开销时间
       -T：仅统计文件/目录        
       -u：每个任务的唯一工作目录
       -v：详细度（每个选项的每个实例递增1）
       -V：详细度值
       -w：要写入每个文件的字节数
       -y：在写入完成后同步文件
       -z：分层目录结构的深度

分层目录结构（树）的示例
----------------------------------

::

                   分层目录结构（树）

                                  =======
                                 |       |  （树节点）
                                  =======
                                 /   |   \
                           ------    |    ------
                          /          |          \
                      =======     =======     =======
                     |       |   |       |   |       |  （叶级）
                      =======     =======     =======

在这个示例中，树的深度为1（z=1），分支因子为3（b=3）。树的顶部节点是根节点。离根节点最远的节点级别是叶子级别。所有由mdtest创建的树都是平衡的。

简单示例
--------------
以下示例以思源一号集群为例。请为各示例分别准备独立的空目录。第一个示例使用 ``-C``，测试结束后会保留创建的文件和目录。

1. 这个命令将创建一个类似上述示例的树，然后每个任务将在每个树节点创建10个文件/目录。将创建三个这样的树（每个迭代一个）。

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -p 64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior
   export UCX_NET_DEVICES=mlx5_0:1
   export OMPI_MCA_btl=^openib

   mdtest -z 1 -b 3 -I 10 -C -i 3

测试结果

::

   -- started at 11/07/2023 14:02:14 --

   mdtest-3.3.0 was launched with 1 total task(s) on 1 node(s)
   Command line used: mdtest '-z' '1' '-b' '3' '-I' '10' '-C' '-i' '3'
   Path: /dssg/home/acct-hpc/hpcxdy/test/mdtest
   FS: 7487.9 TiB   Used FS: 77.4%   Inodes: 3814.7 Mi   Used Inodes: 67.0%

   Nodemap: 1
   1 tasks, 40 files/directories

   SUMMARY rate: (of 3 iterations)
      Operation                      Max            Min           Mean        Std Dev
      ---------                      ---            ---           ----        -------
      Directory creation        :       7737.830       1898.994       5539.577       2592.713
      Directory stat            :          0.000          0.000          0.000          0.000
      Directory removal         :          0.000          0.000          0.000          0.000
      File creation             :       4826.385       4314.873       4610.705        216.379
      File stat                 :          0.000          0.000          0.000          0.000
      File read                 :          0.000          0.000          0.000          0.000
      File removal              :          0.000          0.000          0.000          0.000
      Tree creation             :       7340.325        234.797       4841.319       3261.222
      Tree removal              :          0.000          0.000          0.000          0.000
   -- finished at 11/07/2023 14:02:14 --

2. 在当前工作目录中创建一个深度为5、分支因子为2的目录树。每个任务在每个树节点上操作10个文件/目录。

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -p 64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior
   export UCX_NET_DEVICES=mlx5_0:1
   export OMPI_MCA_btl=^openib

   mdtest -I 10 -z 5 -b 2

测试结果

::

   -- started at 11/07/2023 14:04:55 --

   mdtest-3.3.0 was launched with 1 total task(s) on 1 node(s)
   Command line used: mdtest '-I' '10' '-z' '5' '-b' '2'
   Path: /dssg/home/acct-hpc/hpcxdy/test/mdtest
   FS: 7487.9 TiB   Used FS: 77.4%   Inodes: 3814.7 Mi   Used Inodes: 67.0%

   Nodemap: 1
   1 tasks, 630 files/directories

   SUMMARY rate: (of 1 iterations)
      Operation                      Max            Min           Mean        Std Dev
      ---------                      ---            ---           ----        -------
      Directory creation        :       8063.150       8063.150       8063.150          0.000
      Directory stat            :     285877.774     285877.774     285877.774          0.000
      Directory removal         :      21821.806      21821.806      21821.806          0.000
      File creation             :       8053.735       8053.735       8053.735          0.000
      File stat                 :     285288.229     285288.229     285288.229          0.000
      File read                 :     132316.999     132316.999     132316.999          0.000
      File removal              :       8476.868       8476.868       8476.868          0.000
      Tree creation             :      22422.530      22422.530      22422.530          0.000
      Tree removal              :      21058.275      21058.275      21058.275          0.000
   -- finished at 11/07/2023 14:04:55 --

3. 每个任务在当前路径中的根节点上创建100个文件/目录（根节点没有分支）。这将执行三次，迭代中计算聚合值。

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -p 64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior
   export UCX_NET_DEVICES=mlx5_0:1
   export OMPI_MCA_btl=^openib

   mdtest -n 100 -i 3

测试结果

::

   -- started at 11/07/2023 14:09:22 --

   mdtest-3.3.0 was launched with 1 total task(s) on 1 node(s)
   Command line used: mdtest '-n' '100' '-i' '3'
   Path: /dssg/home/acct-hpc/hpcxdy/test/mdtest
   FS: 7487.9 TiB   Used FS: 77.4%   Inodes: 3814.7 Mi   Used Inodes: 67.0%

   Nodemap: 1
   1 tasks, 100 files/directories

   SUMMARY rate: (of 3 iterations)
      Operation                      Max            Min           Mean        Std Dev
      ---------                      ---            ---           ----        -------
      Directory creation        :      29598.602      24151.649      26791.562       2226.847
      Directory stat            :     528368.082     520410.500     524339.827       3249.423
      Directory removal         :      23142.737      22403.642      22895.651        347.904
      File creation             :      27976.199      19203.375      24963.815       4074.675
      File stat                 :     531245.186     524915.095     528648.255       2706.261
      File read                 :     178095.024     175329.708     176263.574       1295.116
      File removal              :      23606.118      15639.633      20943.016       3750.070
      Tree creation             :      27059.938       4670.584      12952.803      10025.568
      Tree removal              :      14532.983      13990.906      14203.328        236.318
   -- finished at 11/07/2023 14:09:22 --

4. 每个任务在当前目录中创建一个目录树。每棵树的深度为3，分支因子为5。在每棵树的每个节点上都操作了五个文件/目录。

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH -p 64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior
   export UCX_NET_DEVICES=mlx5_0:1
   export OMPI_MCA_btl=^openib

   mdtest -I 5 -z 3 -b 5 -u

测试结果

::

   -- started at 11/07/2023 14:09:59 --

   mdtest-3.3.0 was launched with 1 total task(s) on 1 node(s)
   Command line used: mdtest '-I' '5' '-z' '3' '-b' '5' '-u'
   Path: /dssg/home/acct-hpc/hpcxdy/test/mdtest
   FS: 7487.9 TiB   Used FS: 77.4%   Inodes: 3814.7 Mi   Used Inodes: 67.0%

   Nodemap: 1
   1 tasks, 780 files/directories

   SUMMARY rate: (of 1 iterations)
      Operation                      Max            Min           Mean        Std Dev
      ---------                      ---            ---           ----        -------
      Directory creation        :      13937.588      13937.588      13937.588          0.000
      Directory stat            :     322948.871     322948.871     322948.871          0.000
      Directory removal         :      23411.636      23411.636      23411.636          0.000
      File creation             :      16614.880      16614.880      16614.880          0.000
      File stat                 :     327131.260     327131.260     327131.260          0.000
      File read                 :     141012.437     141012.437     141012.437          0.000
      File removal              :      17020.530      17020.530      17020.530          0.000
      Tree creation             :      20008.421      20008.421      20008.421          0.000
      Tree removal              :      23610.532      23610.532      23610.532          0.000
   -- finished at 11/07/2023 14:09:59 --

大规模 mdtest 测试前的验证
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

下面的脚本使用 2 个节点，每节点启动 4 个 MPI 进程，每个进程有独立的目录树（``-u``）。只在叶节点创建文件（``-F -L``），每个进程创建 ``2^4 × 8 = 128`` 个文件，合计 1024 个文件，测试一轮。未设置 ``-w`` 和 ``-e``，测试的是空文件的元数据操作。

.. warning::

   请先核对文件数量配额，并与平台确认大规模测试的时间和范围。按原大规模测试的设置（64 个节点，每节点 4 个进程，每进程 16 个叶节点，每个叶节点 4096 个文件），每轮创建 16777216 个文件，100 轮累计创建约 16.8 亿次，会给共享文件系统带来很大压力。

在思源一号上运行
--------------------

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 2
   #SBATCH -n 8
   #SBATCH --ntasks-per-node=4
   #SBATCH -p 64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior
   export UCX_NET_DEVICES=mlx5_0:1
   export OMPI_MCA_btl=^openib

   mpirun -np "$SLURM_NTASKS" mdtest -F -L -z 4 -b 2 -I 8 -i 1 -u

在Pi2.0上运行
-----------------

::

   #!/bin/bash
   #SBATCH --job-name="mdtest"
   #SBATCH -N 2
   #SBATCH -n 8
   #SBATCH --ntasks-per-node=4
   #SBATCH -p cpu
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load gcc openmpi ior

   mpirun -np "$SLURM_NTASKS" mdtest -F -L -z 4 -b 2 -I 8 -i 1 -u
