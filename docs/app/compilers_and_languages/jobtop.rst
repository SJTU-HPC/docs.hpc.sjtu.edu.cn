.. _jobtop:

JobTop 作业监控工具
=======================

JobTop是一个用于监控作业的命令行工具，提供了直观的界面来查看作业CPU平均负载和内存的使用情况。使用该工具可查看正在运行作业的资源使用情况，以及最近两个月内的历史作业资源使用情况。

主要功能
--------

- 显示作业的相关信息，如节点、开始时间、结束时间、状态、最大内存使用率、最大CPU负载
- 保存作业的资源图，包括CPU和内存的使用情况
  
使用方法
--------

在终端中直接运行::

    module load jobtop
    jobtop 作业ID
    如: jobtop 38233514

终端输出::

    Job info:
    Job ID: 38233514
    Nodes: ['node206']
    Start time: 2024-11-05 09:15:27
    End time: 2024-11-21 10:03:48
    State: RUNNING
    Max Memory Usage: 49.98%
    Max CPU Load: 376.38

    Job resources Figure saved as: 38233514_cpu_mem.png

作业资源图
------------

.. image:: ../../img/jobtop1.png
   :alt: JobTop界面预览
   :align: center

注意：

- 作业资源图保存为PNG格式，文件名格式为：作业ID_cpu_mem.png
- 作业资源图保存路径为当前目录

CPU平均负载（1m）
~~~~~~~~~~~~~~~~~

Linux 的 1 分钟平均负载统计可运行的任务（正在使用 CPU 或等待 CPU）以及处于不可中断睡眠的任务（例如等待磁盘 I/O），采用指数加权平均。

例如，40 核系统上的平均负载为 10，仅凭这个数字无法断定 CPU 使用率为 25%。负载较高时，可结合 ``top`` 的 CPU 使用率和进程状态，区分 CPU 计算繁忙和 I/O 等待。


