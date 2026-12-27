.. _glibc:


glibc
===========

简介
----

glibc是GNU发布的libc库，即c运行库。 glibc是linux系统中最底层的api，几乎其它任何运行库都会依赖于glibc。 glibc除了封装linux操作系统所提供的系统服务外，它本身也提供了许多其它一些必要功能服务的实现。

glibc涉及的系统组件多，无法在超算平台上整体部署高版本glibc，如果需要高版本glibc，可通过源码自行安装。

安装代码
-----------

在计算节点的交互式作业中安装到个人目录。若已有 ``12.glibc`` 目录，请换用新的目录名，避免覆盖旧版本。

.. code-block:: bash

    srun -p 64c512g -N 1 -n 1 --cpus-per-task=16 --pty /bin/bash

进入计算节点后执行：

.. code-block:: bash

    prefix="$HOME/01.application/12.glibc"
    mkdir -p "$HOME/01.application" &&
        mkdir "$prefix" && cd "$prefix" &&
        wget https://ftp.gnu.org/gnu/glibc/glibc-2.29.tar.gz &&
        tar -zxvf glibc-2.29.tar.gz &&
        mkdir build && cd build &&
        ../glibc-2.29/configure --prefix="$prefix" &&
        make -j16 && make install &&
        "$prefix/bin/ldd" --version

请先确认安装成功，再决定是否清理本次解压的源码目录。上述命令只检查指定目录中 ``ldd`` 的版本。修改 ``PATH`` 不会自动切换现有程序加载的 glibc。
   
