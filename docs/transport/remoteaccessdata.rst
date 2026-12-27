.. _remoteaccessdata:

通过远程挂载读写超算平台的数据
===============================

要读写超算平台的数据，除了通过登录到集群的登录节点和计算节点直接操作数据，还可以通过
``sshfs`` 挂载家目录到 Windows 或 Linux
主机。下面介绍如何通过远程挂载的方式读写超算平台的数据。

``sshfs`` 介绍
--------------

``sshfs`` 是基于 fuse 构建的 ssh
文件系统客户端程序。无需对远程主机的配置作任何改变，就可以通过 ssh
协议来挂载远程文件系统。

挂载家目录到 Linux 主机
-----------------------

以下以用户 expuser01 为例。请先在本机安装 ``sshfs`` ，然后将示例中的账号名和远端路径替换为自己的信息。在本地家目录中创建空目录作为挂载点，使用 SSHFS 默认的访问限制，仅允许挂载用户访问。

.. code:: bash

   # 挂载 Pi 2.0 集群上的个人家目录
   mkdir ~/mountpoint1 &&
       sshfs expuser01@data.hpc.sjtu.edu.cn:/lustre/home/acct-exp/expuser01/ ~/mountpoint1

   # 挂载思源一号集群上的个人家目录
   mkdir ~/mountpoint2 &&
       sshfs expuser01@sydata.hpc.sjtu.edu.cn:/dssg/home/acct-exp/expuser01/ ~/mountpoint2

若挂载点已存在，请先确认目录为空且尚未挂载，再单独执行相应的 ``sshfs`` 命令。使用 FUSE 3 时，完成操作后可用 ``fusermount3 -u ~/mountpoint1`` 或 ``fusermount3 -u ~/mountpoint2`` 卸载。

挂载家目录到 Windows 主机
-------------------------

.. code:: bash

   # 示例3：在 Windows 系统环境挂载 Pi 2.0 集群上的个人家目录（需要先安装 WinFSP：https://github.com/billziss-gh/winfsp ，再安装sshfs-win：https://github.com/billziss-gh/sshfs-win ）
   # 在Windows的文件资源管理器中点击『映射网络驱动器』： 添加 \\sshfs\expuser01@data.hpc.sjtu.edu.cn 后点击『连接』

   # 示例4：在 Windows 系统环境挂载思源一号集群上的个人家目录（需要先安装 WinFSP：https://github.com/billziss-gh/winfsp ，再安装sshfs-win：https://github.com/billziss-gh/sshfs-win ）
   # 在Windows的文件资源管理器中点击『映射网络驱动器』： 添加 \\sshfs\expuser01@sydata.hpc.sjtu.edu.cn 后点击『连接』
