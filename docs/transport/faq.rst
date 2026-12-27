常见问题
=========

Q：计算节点不能访问互联网/不能下载数据 
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A：** 计算节点是通过proxy节点代理进行网络访问的，因此一些软件需要特定的代理设置。需要找到软件的配置文件，修改软件的代理设置。

a) 对于支持代理环境变量的 Git、wget 和 curl 等工具，请只执行当前集群对应的一组命令。``export`` 使随后从该终端启动的程序能够读取这些变量。

思源一号计算节点

.. code:: bash

   export https_proxy=http://proxy2.pi.sjtu.edu.cn:3128
   export http_proxy=http://proxy2.pi.sjtu.edu.cn:3128
   export no_proxy=puppet,proxy,172.16.0.133,pi.sjtu.edu.cn

π 2.0 计算节点

.. code:: bash

   export http_proxy=http://proxy.pi.sjtu.edu.cn:3004/
   export https_proxy=http://proxy.pi.sjtu.edu.cn:3004/
   export no_proxy=puppet

b) Python、MATLAB、Rstudio、fasterq-dump等软件需要查询软件官网确定配置参数。下方是不同软件的配置片段，不能整段粘贴到终端。请选择对应软件和集群的配置。

.. code:: text

 ### fasterq-dump文件，配置文件路径 ~/.ncbi/user-settings.mkfg

 # 思源一号节点代理设置
 /tools/prefetch/download_to_cache = "true"
 /http/proxy/enabled = "true"
 /http/proxy/path = "http://proxy2.pi.sjtu.edu.cn:3128"

 # π2.0节点代理设置
 /tools/prefetch/download_to_cache = "true"
 /http/proxy/enabled = "true"
 /http/proxy/path = "http://proxy.pi.sjtu.edu.cn:3004"

 ### Python需要在代码里面指定代理设置，不同Python包代理参数可能不同

 # 思源一号节点代理设置
 proxies = {
     'http': 'http://proxy2.pi.sjtu.edu.cn:3128',
     'https': 'http://proxy2.pi.sjtu.edu.cn:3128',
 }
 # π2.0节点代理设置
 proxies = {
     'http': 'http://proxy.pi.sjtu.edu.cn:3004',
     'https': 'http://proxy.pi.sjtu.edu.cn:3004',
 }

 ### MATLAB

 # 思源一号节点代理设置
 proxy2.pi.sjtu.edu.cn:3128

 # π2.0节点代理设置
 proxy.hpc.sjtu.edu.cn:3004

