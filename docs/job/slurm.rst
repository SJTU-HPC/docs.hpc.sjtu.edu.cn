Slurm 作业调度系统
==================

`SLURM <http://slurm.schedmd.com/>`_ （Simple Linux Utility for Resource Management）是一种可扩展的工作负载管理器，已被全世界的国家超级计算机中心广泛采用。
它是免费且开源的，根据\ `GPL通用公共许可证 <http://www.gnu.org/licenses/gpl.html>`__\ 发行。

本文档将协助您通过 Slurm 管理作业。 在这里可以找到更多的工作样本。

如果我们可以提供任何帮助，请随时联系 \ `HPC 邮箱 <mailto:hpc@sjtu.edu.cn>`__\ 。

.. image:: ../img/slurm_pi.png

.. tip:: 由于跨系统文本编码的问题，我们强烈建议您只用英文字符和数字命名文件夹和目录，并且不要使用特殊字符，以确保作业能顺利运行。

Slurm 概览
-----------

======== ==============================
Slurm    功能
======== ==============================
sinfo    集群状态
squeue   排队作业状态
sbatch   作业提交
scontrol 查看和修改作业参数
sacct    已完成作业报告
scancel  删除作业
======== ==============================

``sinfo`` 查看集群状态
-------------------------

========================== ================
Slurm                      功能
========================== ================
``sinfo -N``               查看节点级信息
``sinfo -N --states=idle`` 查看可用节点信息
``sinfo --partition=cpu``  查看队列信息
``sinfo --help``           查看所有选项
========================== ================

节点状态包括：

\ ``drain``\ (节点故障)，\ ``alloc``\ (节点在用)，\ ``idle``\ (节点可用)，\ ``down``\ (节点下线)，\ ``mix``\ (节点部分占用，但仍有剩余资源）。

查看总体资源信息：

.. code:: bash

   $ sinfo
   PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
   cpu         up  7-00:00:0    656   idle cas[001-656]
   dgx2        up  7-00:00:0      8   idle vol[01-08]


``squeue`` 查看作业信息
----------------------------------

============================= ==========================
Slurm                         功能
============================= ==========================
``squeue -j jobid``           查看作业信息
``squeue -l``                 查看细节信息
``squeue -w HOST``            查看特定节点作业信息
``squeue -u USER_LIST``       查看指定用户的作业
``squeue --state=R``          查看特定状态的作业
``squeue --help``             查看所有的选项
============================= ==========================

作业状态包括\ ``R``\ (正在运行)，\ ``PD``\ (正在排队)，\ ``CG``\ (即将完成)，\ ``CD``\ (已完成)。

默认情况下，\ ``squeue``\ 只会展示在排队或在运行的作业。

.. code:: bash

   $ squeue
   JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
   18046      dgx2   ZXLing     eenl  R    1:35:53      1 vol04
   17796      dgx2   python    eexdl  R 3-00:22:04      1 vol02

显示您自己账户下的作业：

.. code:: bash

   $ squeue -u "$USER"
   JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
   17923      dgx2     bash    hpcwj  R 1-12:59:05      1 vol05

``-l``\ 选项可以显示更细节的信息。

.. code:: bash

   $ squeue -l -u "$USER"
   JOBID PARTITION     NAME     USER    STATE       TIME TIME_LIMI  NODES NODELIST(REASON)
   17923      dgx2     bash    hpcwj  RUNNING 1-13:00:53 30-00:00:00    1 vol05

``SBATCH`` 作业提交
----------------------

准备作业脚本然后通过\ ``sbatch``\ 提交是 Slurm 的最常见用法。
为了将作业脚本提交给作业系统，Slurm 使用

.. code:: bash

   $ sbatch jobscript.slurm

Slurm 具有丰富的参数集。 以下最常用的。

+------------------------------------------+-----------------------------------------+
| Slurm                                    | 含义                                    |
+==========================================+=========================================+
| ``-n [count]``                           | 任务总数                                |
+------------------------------------------+-----------------------------------------+
| ``-c [count]``                           | 每个任务需要的 CPU 数                   |
+------------------------------------------+-----------------------------------------+
| ``--ntasks-per-node=[count]``            | 每节点任务数，与 -n 同用时为上限        |
+------------------------------------------+-----------------------------------------+
| ``-p [partition]``                       | 作业队列                                |
+------------------------------------------+-----------------------------------------+
| ``--job-name=[name]``                    | 作业名                                  |
+------------------------------------------+-----------------------------------------+
| ``--output=[file_name]``                 | 标准输出文件                            |
+------------------------------------------+-----------------------------------------+
| ``--error=[file_name]``                  | 标准错误文件                            |
+------------------------------------------+-----------------------------------------+
| ``--time=[dd-hh:mm:ss]``                 | 作业最大运行时长                        |
+------------------------------------------+-----------------------------------------+
| ``--exclusive``                          | 独占节点                                |
+------------------------------------------+-----------------------------------------+
| ``--mail-type=[type]``                   | 通知类型，可选 all, fail,               |
|                                          | end，分别对应全通知、故障通知、结束通知 |
+------------------------------------------+-----------------------------------------+
| ``--mail-user=[mail_address]``           | 通知邮箱                                |
+------------------------------------------+-----------------------------------------+
| ``--nodelist=[nodes]``                   | 指定作业节点                            |
+------------------------------------------+-----------------------------------------+
| ``--exclude=[nodes]``                    | 避免的作业节点                          |
+------------------------------------------+-----------------------------------------+
| ``--dependency=[type:job_id]``           | 作业依赖                                |
+------------------------------------------+-----------------------------------------+
| ``--array=[array_spec]``                 | 序列作业                                |
+------------------------------------------+-----------------------------------------+

请将以下脚本中的示例邮箱替换为自己的邮箱。以下 ``cpu.slurm`` 脚本向 cpu 队列申请 1 个节点，在该节点上执行 ``/bin/hostname`` ，并在作业完成时发送通知。``-N 1`` 只指定节点数，不代表申请了该节点的全部 CPU。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=hostname
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --mail-type=end
   #SBATCH --mail-user=YOU@EMAIL.COM
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   /bin/hostname

用以下方式提交作业：

.. code:: bash

   sbatch cpu.slurm

使用 ``squeue`` 检查作业状态。标准输出和错误信息分别写入提交目录下的 ``作业号.out`` 和 ``作业号.err`` ，文件名中的 ``%j`` 会被替换为作业号。

以下脚本片段申请 80 个任务的资源，每个节点 40 个任务。``sbatch`` 只运行一份批处理脚本，多进程程序需在脚本中另行启动。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=LINPACK
   #SBATCH --partition=cpu
   #SBATCH -N 2
   #SBATCH -n 80
   #SBATCH --ntasks-per-node=40
   #SBATCH --mail-type=end
   #SBATCH --mail-user=YOU@EMAIL.COM
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

以下脚本片段在单个节点上申请 4 个任务和 4 张 GPU 卡。任务与 GPU 的对应关系还需在启动程序时设置。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=GPU_HPL
   #SBATCH --partition=dgx2
   #SBATCH -N 1
   #SBATCH -n 4
   #SBATCH --ntasks-per-node=4
   #SBATCH --gres=gpu:4
   #SBATCH --mail-type=end
   #SBATCH --mail-user=YOU@MAIL.COM
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

以下作业启动一个3任务序列（从0到2），每个任务需要1个CPU内核。请先在提交目录准备 ``vec_0.py``、``vec_1.py`` 和 ``vec_2.py``，将 ``YOUR_ENV_NAME`` 换成已有的 Conda 环境名，并替换示例邮箱。关于集群上的Python，您可以查阅我们的\ `Python文档 <https://docs.hpc.sjtu.edu.cn/app/compilers_and_languages/python.html>`__\ 。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=python_array
   #SBATCH --partition=cpu
   #SBATCH --mail-user=YOU@MAIL.COM
   #SBATCH --mail-type=ALL
   #SBATCH --ntasks=1
   #SBATCH --time=00:30:00
   #SBATCH --array=0-2
   #SBATCH --output=python_array_%A_%a.out
   #SBATCH --error=python_array_%A_%a.err

   module load miniconda3
   source activate YOUR_ENV_NAME || exit 1

   echo "SLURM_JOB_ID: " "$SLURM_JOB_ID"
   echo "SLURM_ARRAY_TASK_ID: " $SLURM_ARRAY_TASK_ID
   echo "SLURM_ARRAY_JOB_ID: " $SLURM_ARRAY_JOB_ID

   python "vec_${SLURM_ARRAY_TASK_ID}.py"

``srun`` 和 ``salloc``  交互式作业
---------------------------------------

``srun``\ 可以启动交互式作业。该操作将阻塞，直到完成或终止。例如，在计算主机上运行\ ``hostname``\ 。

.. code:: bash

   $ srun -N 1 -n 1 -p cpu hostname
   cas006

启动远程主机bash终端：

.. code:: bash

   srun -p cpu -N 1 -n 1 -c 4 --pty /bin/bash

使用 ``exit`` 退出交互式作业即可释放资源。

也可以用 ``salloc`` 申请资源。等待分配成功后，在分配的会话中通过 ``srun`` 进入计算节点：

.. code:: bash

   salloc -N 1 -n 1 -c 4 -p cpu
   srun -N 1 -n 1 -c 4 --pty /bin/bash

先用 ``exit`` 退出计算节点上的 Bash，再用 ``exit`` 结束 ``salloc`` 会话，释放所申请的资源。

``scontrol``: 查看和修改作业参数

+-----------------------------------+-----------------------------------+
| Slurm                             | 功能                              |
+===================================+===================================+
| scontrol show job JOB_ID          | 查看排队或正在运行的作业的信息    |
+-----------------------------------+-----------------------------------+
| scontrol hold JOB_ID              | 暂停JOB_ID                        |
+-----------------------------------+-----------------------------------+
| scontrol release JOB_ID           | 恢复JOB_ID                        |
+-----------------------------------+-----------------------------------+

scontrol hold 命令可使排队中尚未运行的作业暂停被分配运行，被挂起的作业将不被执行。scontrol release 命令可取消挂起。

为尚未运行且没有其他依赖的作业 1235 设置依赖，使其在作业 1234 结束后才能启动。请将两个作业号替换为实际值。

.. code:: bash

   scontrol update JobId=1235 Dependency=afterany:1234

若要求作业 1234 成功完成，请改用 ``afterok:1234`` 。

``sacct`` 查看作业记录

=========================== ====================================
Slurm                       功能
=========================== ====================================
``sacct -l``                查看详细的帐户作业信息
``sacct --states=R``        查看具有特定状态的作业的帐号作业信息
``sacct -S YYYY-MM-DD``     在指定时间后选择处于任意状态的作业
``sacct -o JobID,State``    自定义输出字段
``sacct --help``            查看所有选项
=========================== ====================================

不带参数运行 ``sacct`` 时，默认查询时间范围为当天零点至现在。查询最近 24 小时，请显式指定起始时间。

.. code:: bash

   $ sacct -S now-24hours

查看更多的信息：

.. code:: bash

   $ sacct --format=jobid,jobname,account,partition,ntasks,alloccpus,elapsed,state,exitcode -j 3224

查看各作业步的 ``AveRSS`` 和 ``MaxRSS`` 。它们分别反映该步各任务的平均和最大常驻内存，不能把 ``MaxRSS`` 当作整个作业的内存总量。

.. code:: bash

   $ sacct --format="JobId,AveRSS,MaxRSS" -P -j xxx


Slurm环境变量
-------------

====================== ==========================
Slurm                  功能
====================== ==========================
$SLURM_JOB_ID          作业ID
$SLURM_JOB_NAME        作业名
$SLURM_JOB_PARTITION   队列的名称
$SLURM_NTASKS          任务总数
$SLURM_CPUS_PER_TASK   每个任务请求的 CPU 数
$SLURM_NTASKS_PER_NODE 每个节点请求的任务数
$SLURM_JOB_NUM_NODES   节点数
$SLURM_JOB_NODELIST    节点列表
$SLURM_LOCALID         作业中流程的节点本地任务ID
$SLURM_ARRAY_TASK_ID   作业序列中的任务ID
$SLURM_SUBMIT_DIR      提交作业时所在的目录
$SLURM_SUBMIT_HOST     提交作业的主机名
====================== ==========================

参考教学视频
-------------
`2022 春季用户培训之slurm调度系统 <https://vshare.sjtu.edu.cn/play/1dd022b54619d64368c57de58f81b0d9>`__

参考资料
--------

-  `SLURM Workload Manager <http://slurm.schedmd.com>`__
-  `ACCRE’s SLURM
   Documentation <http://www.accre.vanderbilt.edu/?page_id=2154>`__
-  `Introduction to SLURM (NCCS lunchtime
   series) <http://www.nccs.nasa.gov/images/intro-to-slurm-20131218.pdf>`__
