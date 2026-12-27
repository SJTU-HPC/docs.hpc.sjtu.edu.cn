.. _ollama:

ollama
========

简介
----

ollama是一个开源的大型语言模型服务工具，它允许用户在自己的硬件环境中轻松部署和使用大规模预训练模型。Ollama 的主要功能是在Docker容器内部署和管理大型语言模型（LLM），使得用户能够快速地在本地运行这些模型。它简化了部署过程，通过简单的安装指令，用户可以执行一条命令就在本地运行开源大型语言模型，例如Llama 3。

- 能直接运行大模型，与大模型进行对话
- ollama 命令具有管理大模型的能力
- 本地大模型安全可靠
- 终端直接开始聊天
- 社区提供了支持 web api 方式访问 WebUI


在交我算上安装ollama
--------------------------

下载并解压 Ollama
^^^^^^^^^^^^^^^^^^^^^^^

从 `Ollama 官网 <https://ollama.com/download/ollama-linux-amd64.tar.zst>`__ 下载 Linux x86_64 压缩包并上传至超算。
在压缩包所在目录执行以下命令，将程序和配套库一起解压到家目录。需要 ``zstd`` 和 ``tar``。若目标目录已有安装，请先换用空目录，避免混用不同版本。

.. code:: bash

   mkdir -p "$HOME/opt" && mkdir "$HOME/opt/ollama" &&
       zstd -dc ollama-linux-amd64.tar.zst | tar -xf - -C "$HOME/opt/ollama"

如使用 `交大云盘 <https://pan.sjtu.edu.cn/web/share/15be420e80487d8d972045042a32c90d>`__ 提供的旧版单文件 ``ollama-linux-amd64``，请改用下列命令，同样使用新目录：

.. code:: bash

   mkdir -p "$HOME/opt" && mkdir "$HOME/opt/ollama" &&
       mkdir "$HOME/opt/ollama/bin" &&
       cp ollama-linux-amd64 "$HOME/opt/ollama/bin/ollama" &&
       chmod u+x "$HOME/opt/ollama/bin/ollama"

配置 PATH 环境变量
^^^^^^^^^^^^^^^^^^^^^^^

将可执行文件所在目录加入 ``PATH``，并检查命令解析出的路径：

.. code:: bash

   $ export PATH="$HOME/opt/ollama/bin:$PATH"
   $ command -v ollama

如需在新终端中使用，可将上述 ``export`` 命令添加到 ``~/.bashrc``。

部署Llama3
---------------------------------

申请计算资源
^^^^^^^^^^^^^^^^^

本例使用 1 张 GPU 卡。只需在所在集群申请一次交互式作业：

Pi 2.0： 

.. code:: bash

   $ srun -p dgx2 -N 1 -n 1 --gres=gpu:1 --cpus-per-task=6 --pty /bin/bash

思源1号：

.. code:: bash

   $ srun -p a100 -N 1 -n 1 --gres=gpu:1 --cpus-per-task 16 --pty /bin/bash

运行ollama服务
^^^^^^^^^^^^^^^^^

.. code:: bash

   $ hostname
   $ ollama serve

打开一个新的终端，进入同一计算节点并运行模型
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

确认 ``ollama serve`` 启动成功并保持第一个终端打开。Ollama 默认监听 ``127.0.0.1:11434``。请从登录节点进入上一步 ``hostname`` 显示的作业节点，在那里运行客户端。若提示端口已被占用，请先排查，避免误连其他用户的服务。

.. code:: bash

   $ export PATH="$HOME/opt/ollama/bin:$PATH"
   $ ollama run llama3:8b

初次运行可能需要下载模型。使用结束后，退出客户端，在第一个终端按 ``Ctrl+C`` 停止服务，再用 ``exit`` 退出交互式作业、释放资源。

接下来就可以愉快地与大模型对话了！

.. image:: ../../img/hello_to_llm.png
   :alt: Llama3对话界面

参考资料
--------

-  `ollama 官网 <https://ollama.com/>`__
