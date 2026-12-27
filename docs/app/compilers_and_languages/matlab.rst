.. _matlab:

MATLAB
===============

简介
-------

MATLAB是美国MathWorks公司出品的商业数学软件，用于数据分析、无线通信、深度学习、图像处理与计算机视觉、
信号处理、量化金融与风险管理、机器人，控制系统等领域。

可用的版本
----------------

+----------+---------------------------+
| 集群平台 | 模块名                    |
+==========+===========================+
| 思源一号 | module load matlab/r2022a |
+----------+---------------------------+
| 思源一号 | module load matlab/r2022b |
+----------+---------------------------+
| 思源一号 | module load matlab/r2023a |
+----------+---------------------------+
| 思源一号 | module load matlab/r2023b |
+----------+---------------------------+
| 思源一号 | module load matlab/r2024a |
+----------+---------------------------+
| 思源一号 | module load matlab/r2024b |
+----------+---------------------------+
| 思源一号 | module load matlab/r2025a |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2022a |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2022b |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2023a |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2023b |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2024a |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2024b |
+----------+---------------------------+
| pi 2.0   | module load matlab/r2025a |
+----------+---------------------------+

算例下载
--------

.. code:: bash

   cd ~
   git clone https://github.com/SJTU-HPC/HPCTesting.git

使用MATLAB的方式
------------------------

- `命令行交互式使用 MATLAB`_
- `提交 MATLAB 脚本`_
- `可视化平台部署的 MATLAB`_
- `可视化平台桌面启动 MATLAB`_
- `使用GPU版本的 MATLAB`_
- `多节点并行版的 MATLAB`_


.. _命令行交互式使用 MATLAB:

命令行交互式使用 MATLAB
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

命令行使用 MATLAB，首先在超算平台上申请交互式会话窗口（以思源平台为例）：

.. code:: console

    $ srun -p 64c512g -N 1 -n 1 -c 10 --pty /bin/bash

输入以下命令进入 MATLAB 命令行交互式会话窗口：

.. code:: console

    $ module load matlab/r2022b
    $ matlab
    MATLAB is selecting SOFTWARE OPENGL rendering.

                                        < M A T L A B (R) >
                              Copyright 1984-2022 The MathWorks, Inc.
                         R2022b Update 5 (9.13.0.2193358) 64-bit (glnxa64)
                                         February 10, 2023

    >>

在此交互式窗口内，可以执行 MATLAB 命令：

.. code:: console

    >> a=4;
    >> b=5;
    >> a+b

    ans =

        9

    >>


.. _提交 MATLAB 脚本:

提交 MATLAB 脚本
^^^^^^^^^^^^^^^^^^^^

本节使用 MATLAB R2019a 起支持的 ``matlab -batch`` 非交互运行脚本或函数。执行成功后 MATLAB 自动退出，出错时返回非零退出码。

π 超算提交单核CPU脚本

.. code:: bash

    #!/bin/bash
    #SBATCH -J matlab_test
    #SBATCH -p cpu
    #SBATCH -o %j.out
    #SBATCH -e %j.err
    #SBATCH -n 1
    #SBATCH --ntasks-per-node=1

    module load matlab/r2022a
    cd ~/HPCTesting/matlab/case1 || exit 1
    matlab -batch "test"



思源一号提交单核CPU脚本

.. code:: bash

    #!/bin/bash
    #SBATCH -J matlab_test
    #SBATCH -p 64c512g
    #SBATCH -o %j.out
    #SBATCH -e %j.err
    #SBATCH -n 1
    #SBATCH --ntasks-per-node=1

    module load matlab/r2022a
    cd ~/HPCTesting/matlab/case1 || exit 1
    matlab -batch "test"


使用sbatch命令提交脚本，脚本运行完毕后，在本地将生成一张名为 `1.png` 的图片，如程序运行无误，该图片的内容与本地 `result.png` 内容一致：

.. image:: ../../img/matlab_result.png


多核算例 ``multicore.m`` 在单节点上用 ``parpool(pc, 40)`` 启动 40 个本地 worker。以下两份脚本均为一个任务申请 40 个 CPU 核心。

π 超算提交多核CPU脚本

.. code:: bash

    #!/bin/bash
    #SBATCH -J matlab_test
    #SBATCH -p cpu
    #SBATCH -o %j.out
    #SBATCH -e %j.err
    #SBATCH -n 1
    #SBATCH --cpus-per-task 40

    module load matlab/r2022a
    cd ~/HPCTesting/matlab/case2 || exit 1
    matlab -batch "multicore"


思源一号提交多核CPU脚本

.. code:: bash

    #!/bin/bash
    #SBATCH -J matlab_test
    #SBATCH -p 64c512g
    #SBATCH -o %j.out
    #SBATCH -e %j.err
    #SBATCH -n 1
    #SBATCH --cpus-per-task 40

    module load matlab/r2022a
    cd ~/HPCTesting/matlab/case2 || exit 1
    matlab -batch "multicore"



.. _可视化平台部署的 MATLAB:


可视化平台部署的 MATLAB
^^^^^^^^^^^^^^^^^^^^^^^

可视化平台部署了 MATLAB 应用，可运行MATLAB自带的可视化界面，进行交互操作。


1. 登录可视化平台，选择 MATLAB 应用

使用hpc帐号登录HPC studio（https://studio.hpc.sjtu.edu.cn）后，点击 MATLAB 应用图标

.. image:: ../../img/matlab_studio_click.png


2. 申请资源，选择 MATLAB 版本

点击 MATLAB 图标后会跳转至资源选择界面，该页面上可选择申请的时长、可视化桌面的分辨率、平台资源以及MATLAB版本。

.. image:: ../../img/matlab_studio_resources.png

选择完毕后点击Launch按钮即跳转至会话管理界面，该界面会列出近期正在排队、运行或者已完成的studio会话。

等到该会话完成排队，进入Running状态，点击下方 Launch MATLAB 按钮，即可进入MATLAB应用。

.. image:: ../../img/matlab_studio_session.png

.. image:: ../../img/matlab_studio_running.png

.. _可视化平台桌面启动 MATLAB:

可视化平台桌面启动 MATLAB
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

除了从可视化平台的应用入口直接启动 MATLAB, 也可申请远程桌面，从远程桌面的客户端运行 MATLAB 应用。

1. 启动远程桌面

使用hpc帐号登录HPC studio（https://studio.hpc.sjtu.edu.cn）后，点击"Interactive Apps >> Desktop"。选择需要的核数，session时长（默认1核、1小时），点击"Launch"启动远程桌面。待选项卡显示作业在RUNNING的状态时,点击"Launch Desktop"即可进入远程桌面。

.. image:: ../../img/matlab_studio_desktop_click.png

.. image:: ../../img/matlab_studio_desktop_resources.png

除了从思源一号启动远程桌面外，π 超算也支持启动远程桌面，在选定核数的同时可以同时选定平台：

.. image:: ../../img/matlab_studio_desktop_resources_pi.png


2. 启动MATLAB

远程桌面中点击右键，选择Open Terminal Here打开终端。

.. image:: ../../img/matlab_studio_desktop_terminal.png

在终端中使用命令 ``module load matlab/r2022a && matlab`` , π 超算和思源一号使用的命令一致。

启动后即可使用MATLAB R2022a

.. image:: ../../img/matlab_studio_running.png


.. _使用GPU版本的MATLAB:

使用GPU版本的 MATLAB
^^^^^^^^^^^^^^^^^^^^

可视化平台使用MATLAB GPU版
""""""""""""""""""""""""""""""

1. 启动远程桌面

使用hpc帐号登录HPC studio（https://studio.hpc.sjtu.edu.cn）后，点击"Interactive Apps >> Desktop"。选择需要的核数，session时长（默认1核、1小时），点击"Launch"启动远程桌面。待选项卡显示作业在RUNNING的状态时,点击"Launch Desktop"即可进入远程桌面。

.. image:: ../../img/matlab01.png

选定核数的时候选择思源一号的一张GPU卡：

.. image:: ../../img/matlab-siyuan-gpu.png

2. 启动GPU版本MATLAB

在窗口中启动终端（terminal），在终端输入 ``module load matlab/r2022a && matlab`` ，即可启动GPU版本matlab。

.. image:: ../../img/matlab_studio_desktop_gpu_running.png


提交MATLAB GPU版脚本
"""""""""""""""""""""""

请将下列 ``my_script`` 换成自己的 MATLAB 脚本名，不带 ``.m`` 后缀，并从脚本所在目录提交作业。

**思源一号**

.. code:: bash

    #!/bin/bash
    #SBATCH -J matlab_test
    #SBATCH -p a100
    #SBATCH -o %j.out
    #SBATCH -e %j.err
    #SBATCH -n 1
    #SBATCH -N 1
    #SBATCH --cpus-per-task 16
    #SBATCH --gres gpu:1

    module load matlab/r2022a

    matlab -batch "my_script"

**pi2.0**

.. code:: bash

   #!/bin/bash
   #SBATCH -J matlab_test
   #SBATCH -p dgx2
   #SBATCH -o %j.out
   #SBATCH -e %j.err
   #SBATCH -n 1
   #SBATCH -N 1
   #SBATCH --cpus-per-task 6
   #SBATCH --gres gpu:1

   module load matlab/r2022a
   matlab -batch "my_script"

.. _多节点并行版的 MATLAB:

多节点并行版的 MATLAB
^^^^^^^^^^^^^^^^^^^^^^

1. 首先，进入可视化终端界面

通过 HPC Studio ``https://studio.hpc.sjtu.edu.cn`` 打开远程桌面

.. image:: ../../img/matlab_parallel_1.png

在桌面打开终端，创建 MATLAB 工作目录（可选），加载 MATLAB 环境：

.. code:: bash

   cd ~
   mkdir matlab && cd matlab
   module load matlab/r2022a
   matlab

2. 打开 MATLAB 后，导入 SlurmProfile。SlumProfile 中记录了多节点并行运行的 parpool 设置，导入的配置可以在 Cluster Profile Manager 中确认。

以下配置对应 R2022a、R2023a、R2024a 和 R2025a。请在 MATLAB 命令行窗口选择当前集群对应的根目录，只运行其中一条命令。

Pi 2.0：

.. code:: matlab

   profile_root = '/lustre/opt/contribute/cascadelake/matlab';

思源一号：

.. code:: matlab

   profile_root = '/dssg/opt/icelake/linux-centos8-icelake/contribute/matlab';

然后根据当前 MATLAB 版本导入一份配置，设为默认配置：

.. code:: matlab

   matlab_release = ['R' version('-release')];
   profile_file = fullfile(profile_root, matlab_release, 'ParSlurmProfile', [matlab_release '-SlurmParForUser.mlsettings']);
   profile_master = parallel.importProfile(profile_file);
   if iscell(profile_master)
       disp(profile_master)
       error('Select a single cluster profile before continuing.')
   end
   parallel.defaultClusterProfile(profile_master);

如果列出多个配置，请从中选取当前集群对应的名称，例如选择第一个时执行 ``profile_master = profile_master{1};`` ，然后单独执行 ``parallel.defaultClusterProfile(profile_master);`` 。

在 MATLAB 界面选择 Home -> Parallel -> Create and Manage Clusters，在 Cluster Profile Manager 中查看导入的配置：

.. image:: ../../img/matlab_studio_cluster_profile_manager.png

.. note::
    对于2024a及以后的版本，导入对应集群版本的 SlurmProfile之后，需要在 Cluster Profile Manager 的插件设置中，将 ``Username`` 的值修改为您的超算账号名。

    对于2023a及以前的版本，由于超算登录方式更新（https://docs.hpc.sjtu.edu.cn/login/sshlogin.html），需要重新导入对应集群版本的 SlurmProfile。或者在 Cluster Profile Manager 的 Slurm 插件设置中新增一条，名称为 ``AuthenticationMode``，值为 ``Multifactor``。

.. image:: ../../img/matlab_studio_cluster_profile_plugin_setting.png

.. image:: ../../img/matlab_studio_cluster_profile_plugin_setting_old.png

3.（可选）调整并行池的大小

默认 SlurmProfile 的最大 worker 数目为 200 （ Pi 2.0 ）或 320（思源），如果您需要调整这一数值，具体可以按照以下的 GUI 方式或者命令行方式操作，建议将最大 worker 数设为计算节点总核心数的倍数，Pi 2.0 节点为 40 核，思源一号节点为 64 核。
下面以思源一号为例，将并行池大小调整为 640 worker。

GUI 方式调整并行池大小：

- 在 Cluster Profile Manager 中选择要修改的 SlurmProfile -> Edit，修改 NumWorkers 为需要的值，然后保存。
- 如果需要导出修改之后的配置，选择 Cluster Profile Manager -> Export，将配置保存为文件，下次使用时导入即可。

.. image:: ../../img/matlab_adjust_parpool_gui.png

命令行方式调整并行池大小，需要在 MATLAB 命令行窗口输入：

.. code:: matlab

  p=parcluster();
  p.NumWorkers
  p.NumWorkers=640
  p.saveProfile

.. image:: ../../img/matlab_adjust_parpool_cmd.png

4. 启动并行池

GUI 方式启动并行池：

点击 MATLAB 左下角的并行池图标，选择启动并行池，同时可以查看并行池运行状态。第一次申请资源池时，会要求输入在集群上的账号和密码，然后在整个 matlab session 中均有效。

.. image:: ../../img/matlab_start_parpool_gui.png

命令行方式启动并行池：

运行下方示例前，先在 MATLAB 命令行执行 ``which composite_speedup`` 。如果找不到文件，请先进入算例所在目录或将它添加到 MATLAB 搜索路径。下文的 ``/lustre`` 路径适用于 π 2.0，请在思源一号上使用该集群可访问的算例副本。

例如，在思源一号上使用上述配置启动 320 个 worker，可在 MATLAB 命令行窗口输入 ``parpool(profile_master, 320)``。

**注意：** ``NumWorkers`` 表示该配置可用的 worker 数量。显式指定并行池大小时，请按需填写 worker 数量，确保不超过可用数量，并注意资源费用。

5. 接下来，运行作业

示例作业脚本路径如下所示，具体功能为素因素分解，使用的核数为 1、4、8、32、40、80 和 160 核，生成的图片为不同核数的计算时间与使用1核时的加速比。

.. code:: bash

  /lustre/share/samples/matlab/composite_speedup.m

在 MATLAB 命令行窗口输入：

.. code:: bash

  composite_speedup

6. 运行结果为

.. image:: ../../img/matlab_parallel_2.png


MATLAB代理设置
-------------------------

使用过程中如果遇到 ``Unable to open the requested feature.`` 等网络问题或者不能正常使用 ``Live Editor`` 功能，可以通过设置代理解决。

.. image:: ../../img/matlab_sy_proxy.png

**π 超算代理设置**

``proxy.hpc.sjtu.edu.cn:3004``

**思源一号代理设置**

``proxy2.pi.sjtu.edu.cn:3128``
